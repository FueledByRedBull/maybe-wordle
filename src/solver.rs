use std::{
    array,
    collections::{HashMap, HashSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use anyhow::{Context, Result, anyhow, bail};
use chrono::{DateTime, Days, NaiveDate, Utc};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::{
    config::PriorConfig,
    data::{NytDailyEntry, ProjectPaths, read_history_jsonl, read_word_list},
    experiments::{
        BootstrapConfig, DateRange, EvaluationPlan, ExperimentArtifactMode, GameOutcome,
        PairedDifference, PredictiveConfigProfile, PredictiveExperimentMatrix, PredictiveMetrics,
        PriorEvidenceMetrics, RankedProbabilityObservation, RollingOriginConfig, StudyMeasurement,
        StudySpec, StudyStage, default_diagnostic_suite, predictive_parameter_registry,
        score_multiclass_probabilities, summarize_predictive_outcomes,
        summarize_ranked_probability_observations,
    },
    model::{
        AnswerRecord, ModelVariant, WeightMode, load_model, load_model_with_variant,
        weight_snapshot_for_mode,
    },
    pattern_table::PatternTable,
    predictive::{
        PredictiveCandidateSummary, PredictivePromotionSource, PredictiveRegime,
        PredictiveStateSummary, PredictiveSuggestRequest, PredictiveSuggestResponse,
        PredictiveSuggestionMode, RecoveryMode,
    },
    scoring::{
        ALL_GREEN_PATTERN, PATTERN_SPACE, WORD_LENGTH, decode_feedback, format_feedback_letters,
        parse_feedback, score_guess, score_guess_bytes,
    },
};

mod artifact_identity;
mod books;
mod eval;
mod exhaustive_teacher;
mod finite;
mod online;
mod ranking;
mod search;
mod state;

pub use finite::{
    FiniteSearchCandidate, FiniteSearchOptions, FiniteSearchQuality, FiniteSearchReason,
    FiniteSearchResult,
};

use self::books::write_predictive_artifact;
#[cfg(test)]
use self::eval::*;
use self::state::*;
use self::{ranking::*, search::*};

const HARD_MODE_WORD_LENGTH: usize = 5;
#[derive(Clone, Debug)]
pub struct Suggestion {
    pub value_kind: crate::predictive::types::SuggestionValueKind,
    pub finite_value: Option<FiniteSearchCandidate>,
    pub word: String,
    pub entropy: f64,
    pub solve_probability: f64,
    pub expected_remaining: f64,
    pub force_in_two: bool,
    pub known_absent_letter_hits: usize,
    pub worst_non_green_bucket_size: usize,
    pub largest_non_green_bucket_mass: f64,
    pub large_non_green_bucket_count: usize,
    pub dangerous_mass_bucket_count: usize,
    pub non_green_mass_in_large_buckets: f64,
    pub proxy_cost: Option<f64>,
    pub large_state_score: Option<f64>,
    pub posterior_answer_probability: f64,
    pub lookahead_cost: Option<f64>,
    pub exact_cost: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct AbsurdleSuggestion {
    pub word: String,
    pub entropy: f64,
    pub largest_bucket_size: usize,
    pub second_largest_bucket_size: usize,
    pub multi_answer_bucket_count: usize,
}

#[derive(Clone, Debug)]
pub struct SolveState {
    pub condition_only: bool,
    pub surviving: Vec<usize>,
    pub fallback_surviving: Vec<usize>,
    pub fallback_active: bool,
    pub modeled_weights: Vec<f64>,
    pub recovery_weights: Vec<f64>,
    pub weights: Vec<f64>,
    pub modeled_total_weight: f64,
    pub total_weight: f64,
    pub recovery_mode_used: Option<RecoveryMode>,
}

#[derive(Clone, Debug)]
pub struct SuggestionSnapshot {
    pub word: String,
    pub force_in_two: bool,
    pub worst_non_green_bucket_size: usize,
    pub largest_non_green_bucket_mass: f64,
    pub large_non_green_bucket_count: usize,
    pub dangerous_mass_bucket_count: usize,
    pub non_green_mass_in_large_buckets: f64,
    pub proxy_cost: Option<f64>,
    pub lookahead_cost: Option<f64>,
    pub exact_cost: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct DetailedSolveStep {
    pub guess: String,
    pub feedback: u8,
    pub surviving_before: usize,
    pub surviving_after: usize,
    pub chosen_force_in_two: bool,
    pub alternative_force_in_two: bool,
    pub danger_score: f64,
    pub danger_escalated: bool,
    pub regime_used: PredictiveRegime,
    pub promotion_source: Option<PredictivePromotionSource>,
    pub recovery_mode_used: Option<RecoveryMode>,
    pub fallback_active: bool,
    pub lookahead_pool_base: usize,
    pub lookahead_pool_size: usize,
    pub exact_pool_base: usize,
    pub exact_pool_size: usize,
    pub root_candidate_count: usize,
    pub top_suggestions: Vec<SuggestionSnapshot>,
    pub finite_search: Option<FiniteSearchStepEvidence>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FiniteSearchCandidateEvidence {
    pub word: String,
    pub quality: String,
    pub modeled_failure_probability: Option<f64>,
    pub expected_attempts_remaining: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FiniteSearchStepEvidence {
    pub turn: u8,
    pub reason: String,
    pub nodes_visited: usize,
    pub work_units: usize,
    pub proposal_sampled: bool,
    pub candidate_count: usize,
    pub top_candidates: Vec<FiniteSearchCandidateEvidence>,
}

#[derive(Clone, Debug)]
pub struct DetailedSolveRun {
    pub target: String,
    pub date: NaiveDate,
    pub steps: Vec<DetailedSolveStep>,
    pub solved: bool,
}

impl DetailedSolveRun {
    fn outcome(&self) -> GameOutcome {
        if self.steps.is_empty() {
            GameOutcome::coverage_gap(self.date)
        } else if self.solved {
            GameOutcome::solved(self.date, self.steps.len())
        } else {
            GameOutcome::unsolved(self.date, self.steps.len())
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BacktestStats {
    pub canonical: PredictiveMetrics,
    /// Compatibility alias for `canonical.scheduled_games`.
    pub games: usize,
    /// Compatibility alias for `canonical.conditional_mean_guesses`.
    pub average_guesses: Option<f64>,
    pub p95_guesses: Option<usize>,
    pub max_guesses: Option<usize>,
    pub failures: usize,
    pub coverage_gaps: usize,
    pub average_guesses_ci95: Option<(f64, f64)>,
    pub failure_rate_ci95: (f64, f64),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExperimentResult {
    pub config_id: String,
    pub mode: WeightMode,
    pub variant: ModelVariant,
    pub backtest: BacktestStats,
    pub average_log_loss: Option<f64>,
    pub average_brier: Option<f64>,
    pub average_target_probability: Option<f64>,
    pub average_target_rank: Option<f64>,
    pub prior_evidence: Option<PriorEvidenceMetrics>,
    #[serde(default)]
    pub posterior_calibration: Vec<PosteriorCalibrationSummary>,
    pub execution: ExecutionTelemetry,
    pub failure_penalty_sensitivity: Vec<FailurePenaltyEvidence>,
    pub latency_p95_ms: f64,
    pub session_fallback_cold_ms: Option<f64>,
    pub session_fallback_warm_ms: Option<f64>,
    pub proxy_step_pct: f64,
    pub lookahead_step_pct: f64,
    pub escalated_exact_step_pct: f64,
    pub exact_step_pct: f64,
    #[serde(default)]
    pub finite_step_pct: f64,
    pub terminal_step_pct: f64,
    pub average_lookahead_pool_ratio: f64,
    pub average_exact_pool_ratio: f64,
    pub games: Vec<ExperimentGameResult>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExecutionTelemetry {
    pub total_steps: usize,
    pub proxy_steps: usize,
    pub lookahead_steps: usize,
    pub escalated_exact_steps: usize,
    pub exact_steps: usize,
    #[serde(default)]
    pub finite_steps: usize,
    pub terminal_steps: usize,
    pub danger_escalated_steps: usize,
    pub strict_recovery_steps: usize,
    pub uniform_recovery_steps: usize,
    pub epsilon_repair_steps: usize,
    pub dormant_fallback_steps: usize,
    pub exact_date_opener_artifact_hits: usize,
    pub recent_opener_artifact_hits: usize,
    pub reply_book_hits: usize,
    pub session_fallback_hits: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FailurePenaltyEvidence {
    pub penalty_guesses: f64,
    pub all_game_mean_guesses: f64,
    pub ci95: crate::experiments::MetricInterval,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExperimentGameResult {
    pub target: String,
    pub outcome: GameOutcome,
    pub path: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub finite_search_steps: Vec<FiniteSearchStepEvidence>,
    #[serde(default)]
    pub prior_strata: Option<PriorStrata>,
    #[serde(default)]
    pub posterior_calibration: Vec<PosteriorCalibrationObservation>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PriorStrata {
    pub never_used: bool,
    pub reused: bool,
    pub historical_only: bool,
    pub out_of_core: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PosteriorCalibrationObservation {
    pub turn: u8,
    pub score: Option<crate::experiments::ProbabilityScore>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PosteriorCalibrationSummary {
    pub stratum: String,
    pub turn: u8,
    pub total_states: usize,
    pub scored_states: usize,
    pub mean_score: Option<crate::experiments::ProbabilityScore>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvidenceBaseline {
    pub id: String,
    pub description: String,
    pub artifacts: String,
    pub effective_config_toml: String,
    pub config_fingerprint: String,
    pub paired_vs_selected_default: Option<PairedDifference>,
    pub result: ExperimentResult,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistoricalDiagnosticBaseline {
    pub date_range: String,
    pub scheduled_games: usize,
    pub modeled_games: usize,
    pub coverage_gaps: usize,
    pub conditional_mean_guesses: f64,
    pub average_log_loss: f64,
    pub average_brier_score: f64,
    pub interpretation: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictiveEvidenceArtifact {
    pub schema_version: u32,
    pub identity_format: String,
    pub input_fingerprint: String,
    pub config_fingerprint: String,
    pub scope: String,
    pub sealed_test_evaluated: bool,
    pub evaluation_from: NaiveDate,
    pub evaluation_to: NaiveDate,
    #[serde(default)]
    pub evaluation_selection: String,
    #[serde(default)]
    pub selected_ranges: Vec<DateRange>,
    #[serde(default)]
    pub matrix_source: String,
    #[serde(default)]
    pub matrix_fingerprint: String,
    #[serde(default)]
    pub profile_ids: Vec<String>,
    #[serde(default)]
    pub reference_profile_id: String,
    pub history_snapshot_start: NaiveDate,
    pub history_snapshot_end: NaiveDate,
    pub code_revision: Option<String>,
    pub code_dirty: Option<bool>,
    pub platform: String,
    pub cpu: Option<String>,
    pub release_command: String,
    pub config_toml: String,
    #[serde(default)]
    pub resource_budget: EvidenceResourceBudget,
    #[serde(default)]
    pub resources: EvidenceResourceTelemetry,
    pub historical_diagnostic: HistoricalDiagnosticBaseline,
    pub baselines: Vec<EvidenceBaseline>,
    pub limitations: Vec<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvidenceDateSelection {
    Range(DateRange),
    RollingFolds,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EvidenceResourceBudget {
    pub maximum_seconds: u64,
    pub maximum_memory_mb: u64,
}

impl Default for EvidenceResourceBudget {
    fn default() -> Self {
        Self {
            maximum_seconds: 3_600,
            maximum_memory_mb: 4_096,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EvidenceResourceTelemetry {
    pub generation_compute_ms: u64,
    pub current_working_set_bytes: Option<u64>,
    pub peak_working_set_bytes: Option<u64>,
    pub artifact_sizes: Vec<EvidenceArtifactSize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvidenceArtifactSize {
    pub name: String,
    pub path: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RollingFoldEvidence {
    pub fold_index: usize,
    pub validation: DateRange,
    pub metrics: PredictiveMetrics,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RollingConfigEvidence {
    pub label: String,
    pub config_toml: String,
    pub config_fingerprint: String,
    pub folds: Vec<RollingFoldEvidence>,
    pub aggregate: PredictiveMetrics,
    pub prior_evidence: Option<PriorEvidenceMetrics>,
    pub execution: ExecutionTelemetry,
    pub failure_penalty_sensitivity: Vec<FailurePenaltyEvidence>,
    pub games: Vec<ExperimentGameResult>,
    pub latency_p95_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RollingComparisonArtifact {
    pub schema_version: u32,
    pub top: usize,
    pub identity_format: String,
    pub input_fingerprint: String,
    pub evaluation_plan: EvaluationPlan,
    pub sealed_test_evaluated: bool,
    pub code_revision: Option<String>,
    pub code_dirty: Option<bool>,
    pub baseline: RollingConfigEvidence,
    pub candidate: RollingConfigEvidence,
    pub candidate_minus_baseline: PairedDifference,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrozenPredictiveCandidate {
    pub schema_version: u32,
    pub identity_format: String,
    pub input_fingerprint: String,
    pub freeze_fingerprint: String,
    pub evaluation_plan: EvaluationPlan,
    pub config_toml: String,
    pub config_fingerprint: String,
    pub candidate_label: String,
    pub development_comparison_fingerprint: String,
    pub development_metrics: PredictiveMetrics,
    pub development_paired_difference: PairedDifference,
    pub evaluation_artifact_policy: String,
    pub sealed_test_evaluated: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProspectiveFrozenCandidate {
    pub schema_version: u32,
    pub identity_format: String,
    pub frozen: FrozenPredictiveCandidate,
    pub frozen_at_utc: DateTime<Utc>,
    pub window: DateRange,
    pub pre_window_history_fingerprint: String,
    pub window_fingerprint: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProspectiveEvaluationReport {
    pub schema_version: u32,
    pub identity_format: String,
    pub freeze_fingerprint: String,
    pub input_fingerprint: String,
    pub config_fingerprint: String,
    pub window_fingerprint: String,
    pub pre_window_history_fingerprint: String,
    pub window: DateRange,
    pub frozen_at_utc: DateTime<Utc>,
    pub consumed_at_utc: DateTime<Utc>,
    pub evaluation_artifact_policy: String,
    pub prospective_evaluated: bool,
    pub evaluated_once: bool,
    pub window_data_fingerprint: String,
    pub metrics: PredictiveMetrics,
    pub prior_evidence: Option<PriorEvidenceMetrics>,
    pub execution: ExecutionTelemetry,
    pub games: Vec<ExperimentGameResult>,
    pub latency_p95_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SealedTestReport {
    pub schema_version: u32,
    pub identity_format: String,
    pub freeze_fingerprint: String,
    pub input_fingerprint: String,
    pub config_fingerprint: String,
    pub evaluation_plan: EvaluationPlan,
    pub evaluation_artifact_policy: String,
    pub sealed_test_evaluated: bool,
    pub evaluated_once: bool,
    pub metrics: PredictiveMetrics,
    pub prior_evidence: Option<PriorEvidenceMetrics>,
    pub execution: ExecutionTelemetry,
    pub games: Vec<ExperimentGameResult>,
    pub latency_p95_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SealedTestMarker {
    schema_version: u32,
    window: DateRange,
    evaluation_contract_fingerprint: String,
    window_data_fingerprint: String,
    freeze_fingerprint: String,
    output_path: String,
    status: String,
}

impl PredictiveEvidenceArtifact {
    pub fn validate_identity(&self) -> Result<()> {
        if self.schema_version != eval::BENCHMARK_EVIDENCE_SCHEMA_VERSION
            || self.identity_format != crate::identity::IDENTITY_FORMAT
            || !crate::identity::is_tagged_digest(&self.input_fingerprint)
            || !crate::identity::is_tagged_digest(&self.config_fingerprint)
            || !crate::identity::is_tagged_digest(&self.matrix_fingerprint)
        {
            bail!("benchmark evidence uses an unsupported or mixed identity format; regenerate it");
        }
        if self.sealed_test_evaluated {
            bail!("benchmark evidence must not evaluate the sealed test");
        }
        if !matches!(
            self.evaluation_selection.as_str(),
            "range" | "rolling_folds"
        ) || self.matrix_source.trim().is_empty()
            || self.profile_ids.is_empty()
            || self.reference_profile_id.trim().is_empty()
            || self.selected_ranges.is_empty()
        {
            bail!("benchmark evidence is missing selection or matrix provenance; regenerate it");
        }
        for (index, range) in self.selected_ranges.iter().enumerate() {
            DateRange::new(range.start, range.end)?;
            if index > 0 && self.selected_ranges[index - 1].end >= range.start {
                bail!("benchmark evidence selected ranges must be sorted and non-overlapping");
            }
        }
        let expected_from = self.selected_ranges[0].start;
        let expected_to = self.selected_ranges.last().expect("non-empty ranges").end;
        if self.evaluation_from != expected_from || self.evaluation_to != expected_to {
            bail!("benchmark evidence evaluation span does not match selected ranges");
        }
        let baseline_ids = self
            .baselines
            .iter()
            .map(|baseline| baseline.id.as_str())
            .collect::<Vec<_>>();
        if baseline_ids.len() != self.profile_ids.len()
            || !baseline_ids
                .iter()
                .zip(&self.profile_ids)
                .all(|(actual, expected)| *actual == expected)
            || !self
                .profile_ids
                .iter()
                .any(|profile_id| profile_id == &self.reference_profile_id)
        {
            bail!("benchmark evidence profile provenance does not match its baselines");
        }
        let expected = crate::identity::digest_bytes_tagged(
            "maybe-wordle-benchmark-root-config-v1",
            self.config_toml.as_bytes(),
        );
        if self.config_fingerprint != expected {
            bail!("benchmark evidence config fingerprint mismatch; regenerate it");
        }
        for baseline in &self.baselines {
            eval::validate_evidence_baseline(baseline)?;
        }
        Ok(())
    }
}

impl RollingComparisonArtifact {
    pub fn validate_identity(&self) -> Result<()> {
        if self.schema_version != 5
            || self.identity_format != crate::identity::IDENTITY_FORMAT
            || !crate::identity::is_tagged_digest(&self.input_fingerprint)
        {
            bail!("rolling evidence uses an unsupported or mixed identity format; regenerate it");
        }
        for config in [&self.baseline, &self.candidate] {
            let expected = crate::identity::digest_bytes_tagged(
                "maybe-wordle-rolling-config-v1",
                config.config_toml.as_bytes(),
            );
            if config.config_fingerprint != expected {
                bail!(
                    "rolling config {} fingerprint mismatch; regenerate the evidence",
                    config.label
                );
            }
        }
        Ok(())
    }
}

impl FrozenPredictiveCandidate {
    pub fn validate_identity(&self) -> Result<()> {
        if self.schema_version != 2
            || self.identity_format != crate::identity::IDENTITY_FORMAT
            || !crate::identity::is_tagged_digest(&self.input_fingerprint)
            || !crate::identity::is_tagged_digest(&self.freeze_fingerprint)
            || !crate::identity::is_tagged_digest(&self.config_fingerprint)
            || !crate::identity::is_tagged_digest(&self.development_comparison_fingerprint)
            || self.sealed_test_evaluated
            || self.evaluation_artifact_policy != "artifact_free"
        {
            bail!("frozen candidate identity or policy is invalid; freeze a new candidate");
        }
        let config_fingerprint = crate::identity::digest_bytes_tagged(
            "maybe-wordle-rolling-config-v1",
            self.config_toml.as_bytes(),
        );
        if self.config_fingerprint != config_fingerprint {
            bail!("frozen candidate config fingerprint mismatch");
        }
        let mut hash = crate::identity::CanonicalSha256::new("maybe-wordle-frozen-candidate-v1");
        hash.field(self.input_fingerprint.as_bytes())
            .field(self.config_fingerprint.as_bytes())
            .field(self.development_comparison_fingerprint.as_bytes())
            .field(self.candidate_label.as_bytes())
            .field(self.evaluation_artifact_policy.as_bytes())
            .field(
                &serde_json::to_vec(&self.evaluation_plan)
                    .context("serialize frozen evaluation plan identity")?,
            )
            .field(
                &serde_json::to_vec(&self.development_metrics)
                    .context("serialize frozen development metrics identity")?,
            )
            .field(
                &serde_json::to_vec(&self.development_paired_difference)
                    .context("serialize frozen paired difference identity")?,
            );
        if self.freeze_fingerprint != hash.finish_tagged() {
            bail!("frozen candidate fingerprint mismatch");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RollingEvaluationCheckpoint {
    schema_version: u32,
    source_identity: String,
    evaluation_plan: EvaluationPlan,
    label: String,
    config_toml: String,
    folds: Vec<RollingFoldEvidence>,
    games: Vec<ExperimentGameResult>,
    prior_observations: Vec<RankedProbabilityObservation>,
    execution: ExecutionTelemetry,
}

#[derive(Clone, Debug)]
pub struct DetailedBacktestReport {
    pub summary: BacktestStats,
    pub runs: Vec<DetailedSolveRun>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchRegretChoice {
    pub word: String,
    pub exact_cost: f64,
    pub regret: f64,
    pub matches_optimum: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchRegretObservation {
    pub guess: String,
    pub feedback: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchRegretState {
    pub date: NaiveDate,
    pub target: String,
    pub turn: usize,
    pub surviving_answers: usize,
    pub observations: Vec<SearchRegretObservation>,
    pub production_regime: String,
    pub optimal_word: String,
    pub optimal_exact_cost: f64,
    pub production: SearchRegretChoice,
    pub proxy: SearchRegretChoice,
    pub lookahead: SearchRegretChoice,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchRegretSummary {
    pub states: usize,
    pub exact_matches: usize,
    pub positive_regret_states: usize,
    pub mean_regret: Option<f64>,
    pub maximum_regret: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct SearchRegretRequest {
    pub from: NaiveDate,
    pub to: NaiveDate,
    pub minimum_survivors: usize,
    pub maximum_survivors: usize,
    pub maximum_states: usize,
    pub maximum_seconds: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchRegretReport {
    pub schema_version: u32,
    pub identity_format: String,
    pub input_fingerprint: String,
    pub config_fingerprint: String,
    pub code_revision: Option<String>,
    pub code_dirty: Option<bool>,
    pub evaluation_from: NaiveDate,
    pub evaluation_to: NaiveDate,
    pub state_path_policy: String,
    pub minimum_survivors: usize,
    pub maximum_survivors: usize,
    pub maximum_states: usize,
    pub maximum_seconds: u64,
    pub historical_games: usize,
    pub scanned_games: usize,
    pub available_states: usize,
    pub planned_states: usize,
    pub sampled_states: usize,
    pub complete: bool,
    pub stop_reason: Option<String>,
    pub generation_elapsed_ms: u64,
    pub production: SearchRegretSummary,
    pub proxy: SearchRegretSummary,
    pub lookahead: SearchRegretSummary,
    pub states: Vec<SearchRegretState>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct FiniteSearchRegretValue {
    pub failure_probability: f64,
    pub expected_attempts: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FiniteSearchRegretRuntimeChoice {
    pub word: Option<String>,
    pub value: Option<FiniteSearchRegretValue>,
    pub quality: Option<String>,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FiniteSearchRegretReference {
    pub status: String,
    pub word: Option<String>,
    pub value: Option<FiniteSearchRegretValue>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FiniteSearchRegretState {
    pub date: NaiveDate,
    pub target: String,
    pub turn: usize,
    pub horizon: u8,
    pub surviving_answers: usize,
    pub hard_mode: bool,
    pub observations: Vec<SearchRegretObservation>,
    pub production_regime: String,
    pub runtime: FiniteSearchRegretRuntimeChoice,
    pub exact_fixed_root: FiniteSearchRegretReference,
    pub global_optimum: FiniteSearchRegretReference,
    pub failure_regret: Option<f64>,
    pub attempts_regret: Option<f64>,
    pub matches_optimum: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FiniteSearchRegretSummary {
    pub states: usize,
    pub resolved_states: usize,
    pub unresolved_states: usize,
    pub failure_regret_states: usize,
    pub mean_failure_regret: Option<f64>,
    pub maximum_failure_regret: Option<f64>,
    pub attempts_regret_states: usize,
    pub mean_attempts_regret: Option<f64>,
    pub maximum_attempts_regret: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct FiniteSearchRegretRequest {
    pub from: NaiveDate,
    pub to: NaiveDate,
    pub minimum_survivors: usize,
    pub maximum_survivors: usize,
    pub maximum_states: usize,
    pub maximum_seconds: u64,
    pub hard_mode: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FiniteSearchRegretReport {
    pub schema_version: u32,
    pub identity_format: String,
    pub input_fingerprint: String,
    pub config_fingerprint: String,
    pub code_revision: Option<String>,
    pub code_dirty: Option<bool>,
    pub evaluation_from: NaiveDate,
    pub evaluation_to: NaiveDate,
    pub state_path_policy: String,
    pub reference_kernel: String,
    pub independent_cross_check: String,
    pub rules: String,
    pub search_policy_mode: String,
    pub hard_mode: bool,
    pub minimum_survivors: usize,
    pub maximum_survivors: usize,
    pub maximum_states: usize,
    pub maximum_seconds: u64,
    pub historical_games: usize,
    pub scanned_games: usize,
    pub available_states: usize,
    pub sampled_states: usize,
    pub generation_elapsed_ms: u64,
    pub summary: FiniteSearchRegretSummary,
    pub states: Vec<FiniteSearchRegretState>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SameStateDynamicRegretRuntime {
    pub value: Option<FiniteSearchRegretValue>,
    pub quality: Option<String>,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SameStateDynamicRegretChoice {
    pub runtime: SameStateDynamicRegretRuntime,
    pub reference_status: String,
    pub failure_regret: Option<f64>,
    pub attempts_regret: Option<f64>,
    pub matches_optimum: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SameStateDynamicRegretReport {
    pub schema_version: u32,
    pub identity_format: String,
    pub input_fingerprint: String,
    pub config_fingerprint: String,
    pub code_revision: Option<String>,
    pub code_dirty: Option<bool>,
    pub date: NaiveDate,
    pub turn: usize,
    pub horizon: u8,
    pub state_path_policy: String,
    pub state_identity: String,
    pub active_survivors: usize,
    pub dormant_fallback_survivors: usize,
    pub reference_support_limit: usize,
    pub staged_search_policy_mode: String,
    pub choices_differ: Option<bool>,
    pub reference_status: String,
    pub reference_value: Option<FiniteSearchRegretValue>,
    pub legal_root_count: usize,
    pub maximum_seconds: u64,
    pub generation_elapsed_ms: u64,
    pub staged: SameStateDynamicRegretChoice,
    pub finite_fast_dynamic: SameStateDynamicRegretChoice,
}

#[derive(Clone, Copy, Debug)]
pub struct StagedZeroFailureCertificateRequest {
    pub from: NaiveDate,
    pub to: NaiveDate,
    pub maximum_states: usize,
    pub maximum_seconds: u64,
    pub hard_mode: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StagedZeroFailureCertificateReport {
    pub schema_version: u32,
    pub identity_format: String,
    pub input_fingerprint: String,
    pub config_fingerprint: String,
    pub code_revision: Option<String>,
    pub code_dirty: Option<bool>,
    pub evaluation_from: NaiveDate,
    pub evaluation_to: NaiveDate,
    pub state_path_policy: String,
    pub certificate_scope: String,
    pub hard_mode: bool,
    pub maximum_states: usize,
    pub maximum_seconds: u64,
    pub scheduled_days: u64,
    pub historical_games: usize,
    pub coverage_gaps: u64,
    pub duplicate_history_dates: usize,
    pub scanned_games: usize,
    pub unsupported_target_games: usize,
    pub replayed_games: usize,
    pub path_replay_failures: usize,
    pub selected_roots: usize,
    pub evaluated_roots: usize,
    pub certified_roots: usize,
    pub bucket_cardinality_rejections: usize,
    pub dormant_support_rejections: usize,
    pub unstable_modeled_support_rejections: usize,
    pub missing_dictionary_rejections: usize,
    pub hard_mode_rejections: usize,
    pub transition_rejections: usize,
    pub state_cap_reached: bool,
    pub deadline_reached: bool,
    pub complete: bool,
    pub generation_elapsed_ms: u64,
}

#[derive(Clone, Debug)]
pub struct HardCaseResult {
    pub label: String,
    pub run: DetailedSolveRun,
}

#[derive(Clone, Debug)]
pub struct HardCaseReport {
    pub average_guesses: f64,
    pub failures: usize,
    pub cases: Vec<HardCaseResult>,
}

#[derive(Clone, Debug)]
pub struct TuningEvaluation {
    pub config: PriorConfig,
    pub scheduled_games: usize,
    pub measured_prior_games: usize,
    pub average_guesses: Option<f64>,
    pub all_game_penalized_mean_guesses: f64,
    pub failures: usize,
    pub coverage_gaps: usize,
    pub average_log_loss: Option<f64>,
    pub average_target_rank: Option<f64>,
    pub latency_p95_ms: f64,
    pub hard_case_average_guesses: f64,
    pub hard_case_failures: usize,
    pub proxy_step_pct: f64,
    pub lookahead_step_pct: f64,
    pub escalated_exact_step_pct: f64,
    pub exact_step_pct: f64,
    pub finite_step_pct: f64,
    pub terminal_step_pct: f64,
}

#[derive(Clone, Debug)]
pub struct TunePriorSummary {
    pub evaluation_plan: EvaluationPlan,
    pub search_window_start: NaiveDate,
    pub search_window_end: NaiveDate,
    pub validation_window_start: NaiveDate,
    pub validation_window_end: NaiveDate,
    pub test_window_start: NaiveDate,
    pub test_window_end: NaiveDate,
    pub current: TuningEvaluation,
    pub best: TuningEvaluation,
    pub replacement_toml: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct LiveConfigEvaluation {
    pub config: PriorConfig,
    pub predictive_metrics: PredictiveMetrics,
    pub average_guesses: Option<f64>,
    pub all_game_penalized_mean_guesses: f64,
    pub failures: usize,
    pub coverage_gaps: usize,
    pub latency_p95_ms: f64,
    pub hard_case_average_guesses: f64,
    pub hard_case_failures: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct StudyRunSummary {
    pub state_path: PathBuf,
    pub requested_parallelism: usize,
    pub effective_parallelism: usize,
    pub compute_threads: usize,
    pub completed_trials: usize,
    pub pending_trials: usize,
    pub running_trials: usize,
    pub pruned_trials: usize,
    pub rejected_trials: usize,
    pub failed_trials: usize,
    pub best_trial_number: Option<usize>,
    pub best_measurement: Option<StudyMeasurement>,
    pub best_config: Option<PriorConfig>,
    pub sealed_test_evaluated: bool,
}

#[derive(Clone, Debug)]
pub struct ThreeGuessGapCase {
    pub target: String,
    pub date: NaiveDate,
    pub base_guesses: usize,
    pub aggressive_guesses: usize,
    pub best_forced_guesses: usize,
    pub converted_by_aggressive: bool,
    pub converted_by_targeted_search: bool,
    pub base_path: Vec<String>,
    pub aggressive_path: Vec<String>,
    pub best_forced_path: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ThreeGuessGapReport {
    pub games: usize,
    pub base_average_guesses: Option<f64>,
    pub aggressive_case_average_guesses: f64,
    pub base_four_guess_cases: usize,
    pub aggressive_four_guess_cases: usize,
    pub converted_by_aggressive: usize,
    pub converted_by_targeted_search: usize,
    pub cases: Vec<ThreeGuessGapCase>,
}

#[derive(Clone, Debug)]
pub struct FourGuessTarget {
    pub target: String,
    pub date: NaiveDate,
    pub base_path: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct FourGuessOpenerEvaluation {
    pub opener: String,
    pub average_guesses: f64,
    pub three_guess_solves: usize,
    pub failures: usize,
    pub p95_guesses: usize,
    pub max_guesses: usize,
}

#[derive(Clone, Debug)]
pub struct FourGuessOpenerReport {
    pub games: usize,
    pub targets: Vec<FourGuessTarget>,
    pub evaluations: Vec<FourGuessOpenerEvaluation>,
}

#[derive(Clone, Debug)]
pub struct PredictiveAblationResult {
    pub label: String,
    pub result: ExperimentResult,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictivePriorAblationFold {
    pub fold_index: usize,
    pub validation: DateRange,
    pub scheduled_games: usize,
    pub measured_games: usize,
    pub coverage_gaps: usize,
    pub average_log_loss: Option<f64>,
    pub average_brier: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictivePriorAblationProfile {
    pub label: String,
    pub mode: WeightMode,
    pub variant: ModelVariant,
    pub config_fingerprint: String,
    pub scheduled_games: usize,
    pub measured_games: usize,
    pub coverage_gaps: usize,
    pub average_log_loss: Option<f64>,
    pub average_brier: Option<f64>,
    pub folds: Vec<PredictivePriorAblationFold>,
    pub promotable: bool,
    pub promotion_blockers: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictivePriorAblationReport {
    pub schema_version: u32,
    pub input_fingerprint: String,
    pub matrix_fingerprint: String,
    pub evaluation_plan: EvaluationPlan,
    pub profiles: Vec<PredictivePriorAblationProfile>,
    pub elapsed_ms: u64,
}

#[derive(Clone, Debug)]
pub struct PredictiveOpenerBuildSummary {
    pub path: PathBuf,
    pub opener: String,
    pub as_of: NaiveDate,
    pub config_fingerprint: String,
    pub games: usize,
    pub four_guess_games: usize,
    pub average_guesses: f64,
    pub failures: usize,
    pub holdout_games: usize,
    pub holdout_four_guess_games: usize,
    pub holdout_average_guesses: f64,
    pub holdout_failures: usize,
}

#[derive(Clone, Debug)]
pub struct PredictiveReplyBuildSummary {
    pub path: PathBuf,
    pub opener: String,
    pub reply_count: usize,
    pub third_reply_count: usize,
    pub as_of: NaiveDate,
    pub config_fingerprint: String,
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
struct PredictiveBookIdentity {
    manifest_version: u32,
    model_manifest_hash: String,
    policy_id: String,
    mode: String,
    variant: String,
    config_fingerprint: String,
    as_of: NaiveDate,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct PredictiveOpenerArtifact {
    identity: PredictiveBookIdentity,
    opener: String,
    search_window_start: NaiveDate,
    search_window_end: NaiveDate,
    games: usize,
    #[serde(default)]
    four_guess_games: usize,
    average_guesses: f64,
    failures: usize,
    #[serde(default)]
    holdout_window_start: Option<NaiveDate>,
    #[serde(default)]
    holdout_window_end: Option<NaiveDate>,
    #[serde(default)]
    holdout_games: usize,
    #[serde(default)]
    holdout_four_guess_games: usize,
    #[serde(default)]
    holdout_average_guesses: f64,
    #[serde(default)]
    holdout_failures: usize,
    proxy_cost: Option<f64>,
    lookahead_cost: Option<f64>,
    exact_cost: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct PredictiveThirdReplyEntry {
    second_feedback_pattern: u8,
    reply: String,
    surviving_answers: usize,
    proxy_cost: Option<f64>,
    lookahead_cost: Option<f64>,
    exact_cost: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct PredictiveReplyEntry {
    feedback_pattern: u8,
    reply: String,
    surviving_answers: usize,
    proxy_cost: Option<f64>,
    lookahead_cost: Option<f64>,
    exact_cost: Option<f64>,
    #[serde(default)]
    third_replies: Vec<PredictiveThirdReplyEntry>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct PredictiveReplyBookArtifact {
    identity: PredictiveBookIdentity,
    opener: String,
    replies: Vec<PredictiveReplyEntry>,
}

type SessionReplyCacheKey = (PredictiveBookIdentity, String, u8);
type SessionThirdCacheKey = (PredictiveBookIdentity, String, u8, String, u8);
type SessionReplyCache = Arc<Mutex<HashMap<SessionReplyCacheKey, Option<String>>>>;
type SessionThirdCache = Arc<Mutex<HashMap<SessionThirdCacheKey, Option<String>>>>;

#[derive(Clone, Copy, Debug)]
struct ForcedOpenerEvaluation {
    guess_index: usize,
    games: usize,
    four_guess_games: usize,
    average_guesses: f64,
    p95_guesses: usize,
    max_guesses: usize,
    failures: usize,
}

#[derive(Clone, Debug)]
struct ValidatedOpenerEvaluation {
    word: String,
    primary: ForcedOpenerEvaluation,
    holdout: Option<ForcedOpenerEvaluation>,
}

#[derive(Clone, Copy, Debug)]
struct ForcedSolveScore {
    guesses: usize,
    solved: bool,
}

#[derive(Debug)]
pub struct Solver {
    pub config: PriorConfig,
    pub mode: WeightMode,
    pub variant: ModelVariant,
    data: Arc<SolverData>,
    artifact_dir: PathBuf,
    session_opener_cache: Arc<Mutex<HashMap<PredictiveBookIdentity, Option<String>>>>,
    session_reply_cache: SessionReplyCache,
    session_third_cache: SessionThirdCache,
    identity_cache: Mutex<artifact_identity::PredictiveIdentityCache>,
    #[cfg(test)]
    test_fixture: Option<Arc<crate::test_support::TestDirectory>>,
}

impl Clone for Solver {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            mode: self.mode,
            variant: self.variant,
            data: Arc::clone(&self.data),
            artifact_dir: self.artifact_dir.clone(),
            session_opener_cache: Arc::new(Mutex::new(HashMap::new())),
            session_reply_cache: Arc::new(Mutex::new(HashMap::new())),
            session_third_cache: Arc::new(Mutex::new(HashMap::new())),
            identity_cache: Default::default(),
            #[cfg(test)]
            test_fixture: self.test_fixture.clone(),
        }
    }
}

/// Immutable model input shared by the UI, workers and configured solver clones.
#[derive(Clone, Debug)]
pub struct SolverData {
    pub guesses: Vec<String>,
    pub answers: Vec<AnswerRecord>,
    pub primary_answer_count: usize,
    pub history_dates: Vec<NytDailyEntry>,
    pattern_table: PatternTable,
    guess_index: HashMap<String, usize>,
    answer_to_guess: Vec<Option<usize>>,
    guess_bytes: Vec<[u8; WORD_LENGTH]>,
    answer_bytes: Vec<[u8; WORD_LENGTH]>,
    fallback_tier_mask: Option<Vec<bool>>,
    fallback_tier_fingerprint: Option<String>,
}

fn word_to_bytes(word: &str) -> [u8; WORD_LENGTH] {
    let bytes = word.as_bytes();
    if bytes.len() == WORD_LENGTH {
        [bytes[0], bytes[1], bytes[2], bytes[3], bytes[4]]
    } else {
        let mut out = [b'a'; WORD_LENGTH];
        for (slot, &byte) in out.iter_mut().zip(bytes.iter()) {
            *slot = byte;
        }
        out
    }
}

impl SolverData {
    fn new(
        guesses: Vec<String>,
        answers: Vec<AnswerRecord>,
        primary_answer_count: usize,
        history_dates: Vec<NytDailyEntry>,
        pattern_table: PatternTable,
        guess_index: HashMap<String, usize>,
    ) -> Self {
        let answer_to_guess = answers
            .iter()
            .map(|answer| guess_index.get(&answer.word).copied())
            .collect();
        let guess_bytes = guesses.iter().map(|word| word_to_bytes(word)).collect();
        let answer_bytes = answers
            .iter()
            .map(|answer| word_to_bytes(&answer.word))
            .collect();
        Self {
            guesses,
            answers,
            primary_answer_count,
            history_dates,
            pattern_table,
            guess_index,
            answer_to_guess,
            guess_bytes,
            answer_bytes,
            fallback_tier_mask: None,
            fallback_tier_fingerprint: None,
        }
    }

    fn with_fallback_tier(mut self, mask: Option<Vec<bool>>, fingerprint: Option<String>) -> Self {
        self.fallback_tier_mask = mask;
        self.fallback_tier_fingerprint = fingerprint;
        self
    }

    #[cfg(test)]
    fn rebuild_derived_indexes(&mut self) {
        self.answer_to_guess = self
            .answers
            .iter()
            .map(|answer| self.guess_index.get(&answer.word).copied())
            .collect();
        self.guess_bytes = self
            .guesses
            .iter()
            .map(|word| word_to_bytes(word))
            .collect();
        self.answer_bytes = self
            .answers
            .iter()
            .map(|answer| word_to_bytes(&answer.word))
            .collect();
    }
}

impl std::ops::Deref for Solver {
    type Target = SolverData;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

#[cfg(test)]
struct SolverDataMut<'a>(&'a mut SolverData);

#[cfg(test)]
impl std::ops::Deref for SolverDataMut<'_> {
    type Target = SolverData;

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

#[cfg(test)]
impl std::ops::DerefMut for SolverDataMut<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0
    }
}

#[cfg(test)]
impl Drop for SolverDataMut<'_> {
    fn drop(&mut self) {
        self.0.rebuild_derived_indexes();
    }
}

#[cfg(test)]
impl Solver {
    fn data_mut(&mut self) -> SolverDataMut<'_> {
        *self.identity_cache.get_mut().expect("test identity cache") = Default::default();
        SolverDataMut(Arc::make_mut(&mut self.data))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExactSuggestionMode {
    Exhaustive,
    Pooled,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PredictiveSearchMode {
    ProxyOnly,
    Lookahead,
    EscalatedExact,
    Exact(ExactSuggestionMode),
}

#[derive(Clone, Copy, Debug)]
struct GuessMetrics {
    guess_index: usize,
    entropy: f64,
    solve_probability: f64,
    expected_remaining: f64,
    force_in_two: bool,
    known_absent_letter_hits: usize,
    worst_non_green_bucket_size: usize,
    largest_non_green_bucket_mass: f64,
    high_mass_ambiguous_bucket_count: usize,
    smoothness_penalty: f64,
    large_non_green_bucket_count: usize,
    dangerous_mass_bucket_count: usize,
    non_green_mass_in_large_buckets: f64,
    proxy_cost: f64,
    large_state_score: f64,
    posterior_answer_probability: f64,
}

#[derive(Clone, Copy, Debug)]
struct StateDangerAssessment {
    danger_score: f64,
    dangerous_lookahead: bool,
    dangerous_exact: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct ThreeSolveCoverage {
    mass: f64,
    uncovered_answers: usize,
    uncovered_buckets: usize,
}

type BookTargetWindow = (NaiveDate, NaiveDate, Vec<(NaiveDate, String)>);

#[derive(Clone, Copy, Debug)]
struct GuessMetricContext<'a> {
    subset: &'a [usize],
    weights: &'a [f64],
    total_weight: f64,
    posterior_answer_probability: f64,
}

struct LookaheadCostContext<'a> {
    subset: &'a [usize],
    weights: &'a [f64],
    expanded: bool,
    exact_memo: &'a mut PredictiveMemoMap<ExactSubsetKey, f64>,
    exact_scratch: &'a mut ExactSearchScratch,
    lookahead_memo: &'a mut PredictiveMemoMap<ExactSubsetKey, f64>,
}

struct ExactCostContext<'a> {
    subset: &'a [usize],
    weights: &'a [f64],
    memo: &'a mut PredictiveMemoMap<ExactSubsetKey, f64>,
    best_bound: f64,
    scratch: &'a mut ExactSearchScratch,
    depth: usize,
}

#[derive(Clone, Copy, Debug)]
struct ProxyRowStats {
    entropy: f64,
    largest_non_green_bucket_mass: f64,
    worst_non_green_bucket_size: usize,
    high_mass_ambiguous_bucket_count: usize,
    proxy_cost: f64,
    solve_probability: f64,
    posterior_answer_probability: f64,
    smoothness_penalty: f64,
    known_absent_letter_hits: usize,
    large_non_green_bucket_count: usize,
    dangerous_mass_bucket_count: usize,
    non_green_mass_in_large_buckets: f64,
}

impl ProxyRowStats {
    fn from_metric(metric: &GuessMetrics) -> Self {
        Self {
            entropy: metric.entropy,
            largest_non_green_bucket_mass: metric.largest_non_green_bucket_mass,
            worst_non_green_bucket_size: metric.worst_non_green_bucket_size,
            high_mass_ambiguous_bucket_count: metric.high_mass_ambiguous_bucket_count,
            proxy_cost: metric.proxy_cost,
            solve_probability: metric.solve_probability,
            posterior_answer_probability: metric.posterior_answer_probability,
            smoothness_penalty: metric.smoothness_penalty,
            known_absent_letter_hits: metric.known_absent_letter_hits,
            large_non_green_bucket_count: metric.large_non_green_bucket_count,
            dangerous_mass_bucket_count: metric.dangerous_mass_bucket_count,
            non_green_mass_in_large_buckets: metric.non_green_mass_in_large_buckets,
        }
    }
}

#[derive(Clone, Debug)]
struct SuggestionBatch {
    execution: crate::predictive::types::SearchExecution,
    finite_search: Option<FiniteSearchResult>,
    suggestions: Vec<Suggestion>,
    promoted_word: Option<String>,
    promotion_source: Option<PredictivePromotionSource>,
    promoted_artifact_date: Option<NaiveDate>,
    danger_score: f64,
    danger_escalated: bool,
    regime_used: PredictiveRegime,
    lookahead_pool_base: usize,
    lookahead_pool_size: usize,
    exact_pool_base: usize,
    exact_pool_size: usize,
    root_candidate_count: usize,
}

#[derive(Clone, Copy, Debug)]
struct PredictiveContext<'a> {
    hard_mode: bool,
    as_of: NaiveDate,
    observations: &'a [(String, u8)],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PredictiveBookUsage {
    None,
    DiskOnly,
    Full,
}

#[derive(Clone, Copy)]
struct SolveExecutionPolicy<'a> {
    book_usage: PredictiveBookUsage,
    search_mode: Option<PredictiveSearchMode>,
    forced: &'a [(String, u8)],
    cancelled: &'a (dyn Fn() -> bool + Sync),
}

#[derive(Clone, Copy, Debug)]
struct PredictiveSuggestionFilters {
    mode: PredictiveSuggestionMode,
    hard_mode: bool,
    force_in_two_only: bool,
    forced_search_mode: Option<PredictiveSearchMode>,
}

const EXACT_SUBSET_INLINE_CAPACITY: usize = 16;

#[derive(Clone, Debug)]
struct PromotedPredictiveChoice {
    word: String,
    source: PredictivePromotionSource,
    artifact_date: Option<NaiveDate>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct ExactSubsetKey(ExactSubsetStorage);

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum ExactSubsetStorage {
    Inline {
        len: u8,
        ids: [u16; EXACT_SUBSET_INLINE_CAPACITY],
    },
    Heap(Box<[u16]>),
}

impl ExactSubsetKey {
    fn from_sorted_subset(subset: &[usize]) -> Self {
        debug_assert!(subset.windows(2).all(|window| window[0] < window[1]));
        if subset.len() <= EXACT_SUBSET_INLINE_CAPACITY {
            let mut ids = [0u16; EXACT_SUBSET_INLINE_CAPACITY];
            for (slot, value) in ids.iter_mut().zip(subset.iter().copied()) {
                *slot = u16::try_from(value).expect("predictive exact subset index exceeds u16");
            }
            return Self(ExactSubsetStorage::Inline {
                len: subset.len() as u8,
                ids,
            });
        }
        Self(ExactSubsetStorage::Heap(
            subset
                .iter()
                .copied()
                .map(|value| {
                    u16::try_from(value).expect("predictive exact subset index exceeds u16")
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        ))
    }

    fn from_sorted_u16(subset: &[u16]) -> Self {
        debug_assert!(subset.windows(2).all(|window| window[0] < window[1]));
        if subset.len() <= EXACT_SUBSET_INLINE_CAPACITY {
            let mut ids = [0u16; EXACT_SUBSET_INLINE_CAPACITY];
            ids[..subset.len()].copy_from_slice(subset);
            return Self(ExactSubsetStorage::Inline {
                len: subset.len() as u8,
                ids,
            });
        }
        Self(ExactSubsetStorage::Heap(subset.to_vec().into_boxed_slice()))
    }
}

const PACKED_SUBSET_MAX: usize = 256;

pub(super) struct PackedSubsetPatterns {
    stride: usize,
    local_weights: Vec<f64>,
    local_guess: Vec<Option<usize>>,
    patterns: Vec<u8>,
}

impl PackedSubsetPatterns {
    pub(super) fn build(
        solver: &Solver,
        subset: &[usize],
        weights: &[f64],
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<Self>> {
        if subset.is_empty()
            || subset.len() > PACKED_SUBSET_MAX
            || !subset.windows(2).all(|window| window[0] < window[1])
        {
            return Ok(None);
        }
        let stride = subset.len();
        let mut patterns = vec![0u8; solver.guesses.len() * stride];
        let primary_end = subset.partition_point(|&index| index < solver.primary_answer_count);
        let primary_subset = &subset[..primary_end];
        let fallback_subset = &subset[primary_end..];
        let was_cancelled = std::sync::atomic::AtomicBool::new(false);
        patterns
            .par_chunks_mut(stride)
            .enumerate()
            .for_each(|(guess_index, row)| {
                if guess_index % 64 == 0 && cancelled() {
                    was_cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                if was_cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let pt_row = solver.pattern_table.row(guess_index);
                for (slot, &answer_index) in primary_subset.iter().enumerate() {
                    row[slot] = pt_row[answer_index];
                }
                if !fallback_subset.is_empty() {
                    let guess_bytes = &solver.guess_bytes[guess_index];
                    for (offset, &answer_index) in fallback_subset.iter().enumerate() {
                        row[primary_end + offset] =
                            score_guess_bytes(guess_bytes, &solver.answer_bytes[answer_index]);
                    }
                }
            });
        if was_cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            bail!("predictive search cancelled");
        }
        let local_weights = subset.iter().map(|&index| weights[index]).collect();
        let local_guess = subset
            .iter()
            .map(|&index| solver.answer_to_guess[index])
            .collect();
        Ok(Some(Self {
            stride,
            local_weights,
            local_guess,
            patterns,
        }))
    }

    #[inline]
    pub(super) fn row(&self, guess_index: usize) -> &[u8] {
        let start = guess_index * self.stride;
        &self.patterns[start..start + self.stride]
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.stride
    }
}

struct PackedPartitionFrame {
    masses: [f64; PATTERN_SPACE],
    largest_weights: [f64; PATTERN_SPACE],
    counts: [u16; PATTERN_SPACE],
    offsets: [u16; PATTERN_SPACE],
    cursor: [u16; PATTERN_SPACE],
    touched_patterns: Vec<u8>,
    slots: Vec<u16>,
}

impl PackedPartitionFrame {
    fn new() -> Self {
        Self {
            masses: [0.0; PATTERN_SPACE],
            largest_weights: [0.0; PATTERN_SPACE],
            counts: [0; PATTERN_SPACE],
            offsets: [0; PATTERN_SPACE],
            cursor: [0; PATTERN_SPACE],
            touched_patterns: Vec::with_capacity(PATTERN_SPACE),
            slots: Vec::with_capacity(PACKED_SUBSET_MAX),
        }
    }

    fn reset(&mut self) {
        for pattern in self.touched_patterns.drain(..) {
            let idx = pattern as usize;
            self.masses[idx] = 0.0;
            self.largest_weights[idx] = 0.0;
            self.counts[idx] = 0;
        }
    }

    fn partition(&mut self, row: &[u8], weights: &[f64], subset: &[u16]) {
        self.reset();
        for &slot in subset {
            let s = slot as usize;
            let pattern = row[s] as usize;
            if self.counts[pattern] == 0 {
                self.touched_patterns.push(pattern as u8);
            }
            self.counts[pattern] += 1;
            let weight = weights[s];
            self.masses[pattern] += weight;
            self.largest_weights[pattern] = self.largest_weights[pattern].max(weight);
        }
        let mut running = 0u16;
        for &pattern in &self.touched_patterns {
            let idx = pattern as usize;
            self.offsets[idx] = running;
            self.cursor[idx] = running;
            running += self.counts[idx];
        }
        self.slots.resize(subset.len(), 0);
        for &slot in subset {
            let pattern = row[slot as usize] as usize;
            let pos = self.cursor[pattern] as usize;
            self.slots[pos] = slot;
            self.cursor[pattern] = (pos + 1) as u16;
        }
    }

    #[inline]
    fn bucket_slots(&self, pattern: u8) -> &[u16] {
        let idx = pattern as usize;
        let start = self.offsets[idx] as usize;
        let len = self.counts[idx] as usize;
        &self.slots[start..start + len]
    }
}

struct PackedExactScratch {
    frames: Vec<PackedPartitionFrame>,
    bound: ExactBoundScratch,
    level_candidates: Vec<Vec<(usize, f64)>>,
    level_signatures: Vec<rustc_hash::FxHashSet<[u8; EXACT_SUBSET_INLINE_CAPACITY]>>,
    metrics_buf: Vec<GuessMetrics>,
    posterior_buf: Vec<f64>,
    used_candidate_pool: bool,
}

impl PackedExactScratch {
    fn new() -> Self {
        Self {
            frames: Vec::new(),
            bound: ExactBoundScratch::new(),
            level_candidates: Vec::new(),
            level_signatures: Vec::new(),
            metrics_buf: Vec::new(),
            posterior_buf: Vec::new(),
            used_candidate_pool: false,
        }
    }

    fn frame_mut(&mut self, depth: usize) -> &mut PackedPartitionFrame {
        while self.frames.len() <= depth {
            self.frames.push(PackedPartitionFrame::new());
        }
        &mut self.frames[depth]
    }

    fn take_level_candidates(&mut self, depth: usize) -> Vec<(usize, f64)> {
        while self.level_candidates.len() <= depth {
            self.level_candidates.push(Vec::new());
        }
        let mut buf = std::mem::take(&mut self.level_candidates[depth]);
        buf.clear();
        buf
    }

    fn put_level_candidates(&mut self, depth: usize, mut buf: Vec<(usize, f64)>) {
        buf.clear();
        if depth < self.level_candidates.len() {
            self.level_candidates[depth] = buf;
        }
    }

    fn take_level_signatures(
        &mut self,
        depth: usize,
    ) -> rustc_hash::FxHashSet<[u8; EXACT_SUBSET_INLINE_CAPACITY]> {
        while self.level_signatures.len() <= depth {
            self.level_signatures.push(rustc_hash::FxHashSet::default());
        }
        let mut set = std::mem::take(&mut self.level_signatures[depth]);
        set.clear();
        set
    }

    fn put_level_signatures(
        &mut self,
        depth: usize,
        mut set: rustc_hash::FxHashSet<[u8; EXACT_SUBSET_INLINE_CAPACITY]>,
    ) {
        set.clear();
        if depth < self.level_signatures.len() {
            self.level_signatures[depth] = set;
        }
    }
}

struct ExactBoundScratch {
    masses: [f64; PATTERN_SPACE],
    largest_weights: [f64; PATTERN_SPACE],
    touched_patterns: Vec<u8>,
}

impl ExactBoundScratch {
    fn new() -> Self {
        Self {
            masses: [0.0; PATTERN_SPACE],
            largest_weights: [0.0; PATTERN_SPACE],
            touched_patterns: Vec::with_capacity(PATTERN_SPACE),
        }
    }

    fn reset(&mut self) {
        for pattern in self.touched_patterns.drain(..) {
            self.masses[pattern as usize] = 0.0;
            self.largest_weights[pattern as usize] = 0.0;
        }
    }
}

struct ExactPartitionFrame {
    masses: [f64; PATTERN_SPACE],
    largest_weights: [f64; PATTERN_SPACE],
    touched_patterns: Vec<u8>,
    child_subsets: [Vec<usize>; PATTERN_SPACE],
}

impl ExactPartitionFrame {
    fn new() -> Self {
        Self {
            masses: [0.0; PATTERN_SPACE],
            largest_weights: [0.0; PATTERN_SPACE],
            touched_patterns: Vec::with_capacity(PATTERN_SPACE),
            child_subsets: array::from_fn(|_| Vec::new()),
        }
    }

    fn reset(&mut self) {
        for pattern in self.touched_patterns.drain(..) {
            self.masses[pattern as usize] = 0.0;
            self.largest_weights[pattern as usize] = 0.0;
            self.child_subsets[pattern as usize].clear();
        }
    }
}

struct ExactSearchScratch {
    frames: Vec<ExactPartitionFrame>,
    bound: ExactBoundScratch,
    level_candidates: Vec<Vec<(usize, f64)>>,
    level_signatures: Vec<rustc_hash::FxHashSet<[u8; EXACT_SUBSET_INLINE_CAPACITY]>>,
    // Sticky with the shared memo: a later memo hit may reuse a pooled continuation.
    used_candidate_pool: bool,
}

impl ExactSearchScratch {
    fn new() -> Self {
        Self {
            frames: Vec::new(),
            bound: ExactBoundScratch::new(),
            level_candidates: Vec::new(),
            level_signatures: Vec::new(),
            used_candidate_pool: false,
        }
    }

    fn frame_mut(&mut self, depth: usize) -> &mut ExactPartitionFrame {
        while self.frames.len() <= depth {
            self.frames.push(ExactPartitionFrame::new());
        }
        let frame = &mut self.frames[depth];
        frame.reset();
        frame
    }

    fn take_level_candidates(&mut self, depth: usize) -> Vec<(usize, f64)> {
        while self.level_candidates.len() <= depth {
            self.level_candidates.push(Vec::new());
        }
        let mut buf = std::mem::take(&mut self.level_candidates[depth]);
        buf.clear();
        buf
    }

    fn put_level_candidates(&mut self, depth: usize, mut buf: Vec<(usize, f64)>) {
        buf.clear();
        if depth < self.level_candidates.len() {
            self.level_candidates[depth] = buf;
        }
    }

    fn take_level_signatures(
        &mut self,
        depth: usize,
    ) -> rustc_hash::FxHashSet<[u8; EXACT_SUBSET_INLINE_CAPACITY]> {
        while self.level_signatures.len() <= depth {
            self.level_signatures.push(rustc_hash::FxHashSet::default());
        }
        let mut set = std::mem::take(&mut self.level_signatures[depth]);
        set.clear();
        set
    }

    fn put_level_signatures(
        &mut self,
        depth: usize,
        mut set: rustc_hash::FxHashSet<[u8; EXACT_SUBSET_INLINE_CAPACITY]>,
    ) {
        set.clear();
        if depth < self.level_signatures.len() {
            self.level_signatures[depth] = set;
        }
    }
}

struct GuessMetricScratch {
    masses: [f64; PATTERN_SPACE],
    largest_weights: [f64; PATTERN_SPACE],
    counts: [usize; PATTERN_SPACE],
    touched_patterns: Vec<u8>,
}

type PredictiveMemoMap<K, V> = FxHashMap<K, V>;

impl GuessMetricScratch {
    fn new() -> Self {
        Self {
            masses: [0.0; PATTERN_SPACE],
            largest_weights: [0.0; PATTERN_SPACE],
            counts: [0; PATTERN_SPACE],
            touched_patterns: Vec::with_capacity(PATTERN_SPACE),
        }
    }

    fn reset(&mut self) {
        for pattern in self.touched_patterns.drain(..) {
            self.masses[pattern as usize] = 0.0;
            self.largest_weights[pattern as usize] = 0.0;
            self.counts[pattern as usize] = 0;
        }
    }
}

impl Solver {
    #[inline]
    fn answer_pattern(&self, guess_index: usize, answer_index: usize) -> u8 {
        if answer_index < self.primary_answer_count {
            self.pattern_table.get(guess_index, answer_index)
        } else {
            score_guess_bytes(
                &self.guess_bytes[guess_index],
                &self.answer_bytes[answer_index],
            )
        }
    }

    pub fn from_paths(paths: &ProjectPaths, config: &PriorConfig) -> Result<Self> {
        Self::from_paths_with_settings(
            paths,
            config,
            WeightMode::Weighted,
            ModelVariant::SeedPlusHistory,
        )
    }

    pub fn from_paths_with_mode(
        paths: &ProjectPaths,
        config: &PriorConfig,
        mode: WeightMode,
    ) -> Result<Self> {
        Self::from_paths_with_settings(paths, config, mode, ModelVariant::SeedPlusHistory)
    }

    pub fn from_paths_with_settings(
        paths: &ProjectPaths,
        config: &PriorConfig,
        mode: WeightMode,
        variant: ModelVariant,
    ) -> Result<Self> {
        crate::experiments::validate_predictive_config(config)
            .context("invalid predictive solver config")?;
        let model = if variant == ModelVariant::SeedPlusHistory {
            load_model(paths, config)?
        } else {
            load_model_with_variant(paths, config, variant)?
        };
        let pattern_table = PatternTable::load_or_build(
            paths,
            &model.guesses,
            &model.answers[..model.primary_answer_count],
        )?;
        let guess_index = model
            .guesses
            .iter()
            .enumerate()
            .map(|(index, guess)| (guess.clone(), index))
            .collect::<HashMap<_, _>>();

        let (fallback_tier_mask, fallback_tier_fingerprint) =
            load_fallback_tier_data(paths, config, &model.answers)?;

        Ok(Self {
            config: config.clone(),
            mode,
            variant: model.variant,
            data: std::sync::Arc::new(
                crate::solver::SolverData::new(
                    model.guesses,
                    model.answers,
                    model.primary_answer_count,
                    model.history,
                    pattern_table,
                    guess_index,
                )
                .with_fallback_tier(fallback_tier_mask, fallback_tier_fingerprint),
            ),
            artifact_dir: paths.derived_predictive.clone(),
            session_opener_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_reply_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_third_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            identity_cache: Default::default(),
            #[cfg(test)]
            test_fixture: None,
        })
    }
}

fn load_fallback_tier_data(
    paths: &ProjectPaths,
    config: &PriorConfig,
    answers: &[AnswerRecord],
) -> Result<(Option<Vec<bool>>, Option<String>)> {
    let Some(tier) = &config.fallback_tier else {
        return Ok((None, None));
    };
    let path = if tier.words_path.is_absolute() {
        tier.words_path.clone()
    } else {
        paths.root.join(&tier.words_path)
    };
    let mut words = read_word_list(&path)
        .with_context(|| format!("failed to load fallback_tier list {}", path.display()))?;
    words.sort_unstable();
    words.dedup();
    if words.is_empty() {
        bail!("fallback_tier list {} is empty", path.display());
    }
    let mut hash = crate::identity::CanonicalSha256::new("maybe-wordle-fallback-tier-v1");
    for word in &words {
        hash.field(word.as_bytes());
    }
    let fingerprint = hash.finish_hex();
    let word_set = words.iter().map(String::as_str).collect::<HashSet<_>>();
    let mask = answers
        .iter()
        .map(|answer| word_set.contains(answer.word.as_str()))
        .collect::<Vec<_>>();
    if !answers
        .iter()
        .enumerate()
        .any(|(index, answer)| !answer.in_seed && mask[index])
    {
        bail!(
            "fallback_tier list {} matched no unlisted answers",
            path.display()
        );
    }
    Ok((Some(mask), Some(fingerprint)))
}

#[derive(Clone, Debug)]
struct PriorMetrics {
    target_probability: f64,
    target_rank: usize,
    log_loss: f64,
    brier: f64,
    top_probability: f64,
    top_prediction_correct: bool,
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, fs};

    use chrono::NaiveDate;

    use crate::{
        config::{PriorConfig, SearchPolicyMode},
        data::{NytDailyEntry, ProjectPaths},
        experiments::DateRange,
        model::{AnswerRecord, ModelVariant, WeightMode},
        pattern_table::PatternTable,
        predictive::{PredictiveSuggestRequest, PredictiveSuggestionMode, RecoveryMode},
        scoring::{ALL_GREEN_PATTERN, format_feedback_letters, score_guess},
    };

    use super::{
        AbsurdleSuggestion, EvidenceDateSelection, EvidenceResourceBudget, ExactSearchScratch,
        ExactSubsetKey, ExactSubsetStorage, ExactSuggestionMode, ForcedOpenerEvaluation,
        GuessMetrics, PredictiveBookUsage, PredictiveMemoMap, PredictiveOpenerArtifact,
        PredictiveReplyBookArtifact, PredictiveReplyEntry, PredictiveSearchMode,
        PredictiveThirdReplyEntry, Solver, StateDangerAssessment, Suggestion,
        compare_absurdle_suggestions, compare_exact_costs, compare_final_turn,
        compare_forced_openers, compare_guess_metrics, compare_guess_metrics_for_state,
        compare_lookahead, compare_suggestions, compare_suggestions_for_state,
        count_masked_letters, exact_suggestion_mode, known_absent_letter_mask,
        predictive_search_mode, should_replace_forced_opener, should_use_final_turn_objective,
        should_use_second_guess_coverage,
    };

    use super::books::write_predictive_artifact;
    use super::state::hard_mode_violation_message as hard_mode_violation;

    pub(super) fn test_solver(words: &[&str]) -> Solver {
        test_solver_with_answer_count(words, words.len())
    }

    pub(super) fn test_solver_with_answer_count(words: &[&str], answer_count: usize) -> Solver {
        assert!(answer_count > 0 && answer_count <= words.len());
        let guesses = words
            .iter()
            .map(|word| (*word).to_string())
            .collect::<Vec<_>>();
        let answers = words[..answer_count]
            .iter()
            .map(|word| AnswerRecord {
                word: (*word).to_string(),
                in_seed: true,
                manual_entry: false,
                manual_weight: 1.0,
                history_dates: Vec::new(),
            })
            .collect::<Vec<_>>();
        let fixture = crate::test_support::TestDirectory::new("solver-fixture");
        let pattern_root = fixture.path().to_path_buf();
        let _ = std::fs::remove_dir_all(&pattern_root);
        std::fs::create_dir_all(&pattern_root).expect("pattern root");
        let pattern_table =
            PatternTable::load_or_build_at(&pattern_root.join("pattern.bin"), &guesses, &answers)
                .expect("pattern table");
        Solver {
            config: PriorConfig::default(),
            mode: WeightMode::Uniform,
            variant: ModelVariant::SeedPlusHistory,
            data: std::sync::Arc::new(crate::solver::SolverData::new(
                guesses.clone(),
                answers,
                answer_count,
                Vec::new(),
                pattern_table,
                guesses
                    .iter()
                    .enumerate()
                    .map(|(index, guess)| (guess.clone(), index))
                    .collect::<HashMap<_, _>>(),
            )),
            artifact_dir: pattern_root.join("predictive"),
            session_opener_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_reply_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_third_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            identity_cache: Default::default(),
            test_fixture: Some(std::sync::Arc::new(fixture)),
        }
    }

    fn finite_fast_dynamic_mode() -> SearchPolicyMode {
        serde_json::from_str(r#""finite_fast_dynamic""#)
            .expect("deserialize finite_fast_dynamic mode")
    }

    #[test]
    fn solver_clones_share_immutable_inputs_but_keep_game_state_independent() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let cloned = solver.clone();
        assert_eq!(solver.guesses.as_ptr(), cloned.guesses.as_ptr());
        assert_eq!(solver.answers.as_ptr(), cloned.answers.as_ptr());
        assert_eq!(solver.history_dates.as_ptr(), cloned.history_dates.as_ptr());
        assert!(std::ptr::eq(&solver.pattern_table, &cloned.pattern_table));
        assert!(std::ptr::eq(&solver.guess_index, &cloned.guess_index));
        assert!(!std::sync::Arc::ptr_eq(
            &solver.session_opener_cache,
            &cloned.session_opener_cache
        ));
        assert!(!std::sync::Arc::ptr_eq(
            &solver.session_reply_cache,
            &cloned.session_reply_cache
        ));
        assert!(!std::sync::Arc::ptr_eq(
            &solver.session_third_cache,
            &cloned.session_third_cache
        ));
        let date = NaiveDate::from_ymd_opt(2026, 3, 9).unwrap();
        let original = solver.initial_state(date);
        let mut changed = cloned.initial_state(date);
        cloned
            .apply_feedback(&mut changed, "cigar", ALL_GREEN_PATTERN)
            .unwrap();
        assert_eq!(original.surviving.len(), 4);
        assert_eq!(changed.surviving.len(), 1);
    }

    #[test]
    fn cloned_test_solver_retains_its_owned_fixture_until_the_last_drop() {
        let solver = test_solver(&["cigar", "rebut"]);
        let root = solver.test_fixture.as_ref().unwrap().path().to_owned();
        let cloned = solver.clone();
        assert!(root.is_dir());
        drop(solver);
        assert!(root.is_dir());
        assert_eq!(cloned.guesses.len(), 2);
        drop(cloned);
        assert!(!root.exists());
    }

    #[test]
    fn absurdle_cancellation_is_explicit_and_does_not_change_later_results() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let expected = solver.absurdle_suggestions(&[], 4).expect("baseline");
        assert!(
            solver
                .absurdle_suggestions_cancellable(&[], 4, &|| true)
                .is_err()
        );
        let calls = AtomicUsize::new(0);
        let error = solver
            .absurdle_suggestions_cancellable(&[], 4, &|| {
                calls.fetch_add(1, Ordering::Relaxed) >= 3
            })
            .expect_err("cancel mid-scan");
        assert!(error.to_string().contains("cancel"));
        let actual = solver
            .absurdle_suggestions_cancellable(&[], 4, &|| false)
            .expect("retry");
        assert_eq!(
            expected.iter().map(|row| &row.word).collect::<Vec<_>>(),
            actual.iter().map(|row| &row.word).collect::<Vec<_>>()
        );
        for (left, right) in expected.iter().zip(&actual) {
            assert_eq!(left.entropy, right.entropy);
            assert_eq!(left.largest_bucket_size, right.largest_bucket_size);
        }
        assert!(
            solver
                .absurdle_suggestions(&[("cigar".into(), ALL_GREEN_PATTERN)], 4)
                .expect("solved")
                .is_empty()
        );
    }

    #[test]
    fn shared_history_transition_checks_vocabulary_clues_and_hard_mode() {
        use crate::game::{GameRules, try_append_observation};
        let solver = test_solver(&["allee", "llama", "apple", "ample"]);
        let date = NaiveDate::from_ymd_opt(2026, 1, 1).unwrap();
        let history = vec![("allee".into(), score_guess("allee", "llama"))];
        for (guess, feedback, hard) in [
            ("zzzzz", "00000", false),
            ("llama", "00000", false),
            ("apple", "00000", true),
        ] {
            assert!(
                try_append_observation(&history, guess, feedback, GameRules::Wordle, |next| solver
                    .validate_game_history(date, next, hard)
                    .map(|_| ()))
                .is_err()
            );
            assert_eq!(history.len(), 1);
        }
        let next = try_append_observation(&history, "llama", "22222", GameRules::Wordle, |next| {
            solver.validate_game_history(date, next, true).map(|_| ())
        })
        .expect("duplicate clues respected");
        assert_eq!(next.len(), 2);
        assert_eq!(history.len(), 1);
    }

    #[test]
    fn finite_fast_dynamic_has_dynamic_root_belief() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let mode = finite_fast_dynamic_mode();
        assert_eq!(mode.label(), "finite_fast_dynamic");
        assert!(mode.is_finite());
        assert!(!mode.uses_fixed_belief());
        solver.config.search_policy_mode = mode;

        let state = solver.initial_state(NaiveDate::from_ymd_opt(2026, 1, 1).expect("date"));

        assert!(!state.condition_only);
    }

    #[test]
    fn finite_fast_dynamic_suggestions_report_dynamic_finite_results() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        solver.config.search_policy_mode = finite_fast_dynamic_mode();
        let observations = Vec::new();
        let request = PredictiveSuggestRequest {
            puzzle_date: NaiveDate::from_ymd_opt(2026, 1, 1).expect("date"),
            observations: &observations,
            top: 2,
            hard_mode: false,
            force_in_two_only: false,
            mode: PredictiveSuggestionMode::LiveOnly,
        };

        let response = solver.suggest_predictive(request).expect("suggestions");

        assert_eq!(response.model_version, "predictive-finite-dynamic-v1");
        assert!(
            response
                .suggestions
                .first()
                .and_then(|suggestion| suggestion.finite_value.as_ref())
                .is_some()
        );
    }

    #[test]
    fn finite_fast_keeps_fixed_root_belief_and_model_identity() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        solver.config.search_policy_mode = SearchPolicyMode::FiniteFast;
        let date = NaiveDate::from_ymd_opt(2026, 1, 1).expect("date");
        assert!(solver.initial_state(date).condition_only);
        let observations = Vec::new();
        let response = solver
            .suggest_predictive(PredictiveSuggestRequest {
                puzzle_date: date,
                observations: &observations,
                top: 1,
                hard_mode: false,
                force_in_two_only: false,
                mode: PredictiveSuggestionMode::LiveOnly,
            })
            .expect("suggestions");
        assert_eq!(response.model_version, "predictive-finite-v1");
    }

    #[test]
    fn finite_backtests_do_not_share_deadlines_across_parallel_games() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        solver.config.search_policy_mode = crate::config::SearchPolicyMode::FiniteFast;
        let start = NaiveDate::from_ymd_opt(2024, 1, 4).unwrap();
        let games = solver
            .answers
            .iter()
            .enumerate()
            .map(|(index, answer)| NytDailyEntry {
                id: None,
                solution: answer.word.clone(),
                print_date: start + chrono::Days::new(index as u64),
                days_since_launch: None,
                editor: None,
            })
            .collect::<Vec<_>>();
        let caller = std::thread::current().id();
        let progress = |_, _| assert_eq!(std::thread::current().id(), caller);
        let report = solver
            .backtest_selected_games_with_progress(
                &games.iter().collect::<Vec<_>>(),
                1,
                PredictiveBookUsage::None,
                Some(&progress),
            )
            .unwrap();
        assert_eq!(report.runs.len(), games.len());
        for run in &report.runs {
            assert!(!run.steps.is_empty());
            for (index, step) in run.steps.iter().enumerate() {
                let trace = step.finite_search.as_ref().expect("finite step trace");
                assert_eq!(trace.turn, (index + 1) as u8);
                assert!(trace.work_units > 0);
                assert!(trace.candidate_count > 0);
                assert_eq!(trace.top_candidates[0].word, step.guess);
            }
        }
        solver.data_mut().history_dates = games;
        let artifact = solver
            .experiment_report(start, start, 1)
            .expect("finite experiment evidence");
        assert_eq!(artifact.games.len(), 1);
        assert_eq!(
            artifact.games[0].finite_search_steps.len(),
            artifact.games[0].path.len()
        );
        let json = serde_json::to_string(&artifact.games[0]).expect("serializable trace");
        assert!(json.contains("finite_search_steps"));
    }

    #[test]
    fn evaluation_diagnostics_use_the_supplied_puzzle_date() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        solver.config.search_policy_mode = crate::config::SearchPolicyMode::ProxyOnly;
        let date = NaiveDate::from_ymd_opt(2024, 1, 4).unwrap();
        assert!(
            solver
                .benchmark_predictive_latency(date, 1)
                .unwrap()
                .is_finite()
        );
        // MIN cannot have a preceding history cutoff. A hidden today() would
        // incorrectly make both diagnostics succeed instead of rejecting it.
        assert!(
            solver
                .benchmark_predictive_latency(NaiveDate::MIN, 1)
                .is_err()
        );
        assert!(
            solver
                .hard_case_report_with_book_usage(NaiveDate::MIN, 5, PredictiveBookUsage::None)
                .is_err()
        );
    }

    #[test]
    fn predictive_suggestions_exclude_non_progressing_guesses() {
        let mut solver =
            test_solver_with_answer_count(&["cigar", "rebut", "sissy", "humph", "zzzzz"], 4);
        solver.config.search_policy_mode = crate::config::SearchPolicyMode::ProxyOnly;
        let state = solver.initial_state(NaiveDate::from_ymd_opt(2026, 1, 1).expect("date"));
        let suggestions = solver
            .suggestions(&state, solver.guesses.len())
            .expect("suggestions");

        assert!(
            suggestions
                .iter()
                .all(|suggestion| suggestion.word != "zzzzz")
        );
        assert!(suggestions.iter().all(|suggestion| {
            let guess_index = solver.guess_index[&suggestion.word];
            state
                .surviving
                .iter()
                .filter(|answer_index| {
                    solver.answer_pattern(guess_index, **answer_index) != ALL_GREEN_PATTERN
                })
                .fold(HashMap::<u8, usize>::new(), |mut counts, answer_index| {
                    *counts
                        .entry(solver.answer_pattern(guess_index, *answer_index))
                        .or_default() += 1;
                    counts
                })
                .values()
                .copied()
                .max()
                .unwrap_or(0)
                < state.surviving.len()
        }));
    }

    #[test]
    fn pooled_exact_suggestions_expose_the_cost_used_for_ranking() {
        let mut solver = test_solver(&[
            "cigar", "rebut", "sissy", "humph", "awake", "blush", "focal", "evade",
        ]);
        solver.config.exact_threshold = 8;
        solver.config.exact_exhaustive_threshold = 2;
        solver.config.exact_candidate_pool = 4;
        let state = solver.initial_state(NaiveDate::from_ymd_opt(2026, 1, 1).expect("date"));
        let suggestions = solver.suggestions(&state, 5).expect("suggestions");

        assert!(
            suggestions
                .first()
                .expect("top suggestion")
                .exact_cost
                .is_some()
        );
    }

    #[test]
    fn proxy_preview_returns_immediately_rankable_results_without_exact_refinement() {
        let mut solver = test_solver(&[
            "cigar", "rebut", "sissy", "humph", "awake", "blush", "focal", "evade",
        ]);
        solver.config.exact_threshold = 8;
        solver.config.exact_exhaustive_threshold = 2;
        solver.config.exact_candidate_pool = 4;
        let observations = Vec::new();
        let request = PredictiveSuggestRequest {
            puzzle_date: NaiveDate::from_ymd_opt(2026, 1, 1).expect("date"),
            observations: &observations,
            top: 5,
            hard_mode: false,
            force_in_two_only: false,
            mode: PredictiveSuggestionMode::LiveOnly,
        };
        let preview = solver
            .suggest_predictive_proxy_preview(request)
            .expect("proxy preview");

        assert_eq!(preview.state.surviving, solver.answers.len());
        assert!(!preview.suggestions.is_empty());
        assert!(preview.suggestions.iter().all(
            |suggestion| suggestion.exact_cost.is_none() && suggestion.lookahead_cost.is_none()
        ));
        assert!(preview.candidates.len() == solver.answers.len());
    }

    fn slow_exact_best_cost(
        solver: &Solver,
        subset: &[usize],
        weights: &[f64],
        memo: &mut HashMap<Vec<usize>, f64>,
    ) -> f64 {
        if subset.is_empty() {
            return 0.0;
        }
        if subset.len() == 1 {
            return 1.0;
        }
        if let Some(value) = memo.get(subset) {
            return *value;
        }
        let total_weight = subset.iter().map(|index| weights[*index]).sum::<f64>();
        let mut best = f64::INFINITY;
        for guess_index in 0..solver.guesses.len() {
            let mut children = HashMap::<u8, Vec<usize>>::new();
            for answer_index in subset {
                children
                    .entry(solver.answer_pattern(guess_index, *answer_index))
                    .or_default()
                    .push(*answer_index);
            }
            if children
                .iter()
                .any(|(pattern, child)| *pattern != ALL_GREEN_PATTERN && child == subset)
            {
                continue;
            }
            let mut cost = 1.0;
            for (pattern, child) in children {
                if pattern == ALL_GREEN_PATTERN {
                    continue;
                }
                let mass = child.iter().map(|index| weights[*index]).sum::<f64>();
                if mass == 0.0 {
                    continue;
                }
                cost += (mass / total_weight) * slow_exact_best_cost(solver, &child, weights, memo);
            }
            best = best.min(cost);
        }
        assert!(
            best.is_finite(),
            "slow exact reference found no progressing guess"
        );
        memo.insert(subset.to_vec(), best);
        best
    }

    fn slow_heuristic_reply_cost(solver: &Solver, subset: &[usize], weights: &[f64]) -> f64 {
        let total_weight = subset.iter().map(|index| weights[*index]).sum::<f64>();
        assert!(total_weight.is_finite() && total_weight > 0.0);
        let pattern_space_log = (super::PATTERN_SPACE as f64).log2();
        let mut best = f64::INFINITY;

        for guess_index in 0..solver.guesses.len() {
            let mut counts = [0usize; super::PATTERN_SPACE];
            let mut masses = [0.0_f64; super::PATTERN_SPACE];
            let mut largest_weights = [0.0_f64; super::PATTERN_SPACE];
            let mut weighted_log_sums = [0.0_f64; super::PATTERN_SPACE];
            for answer_index in subset {
                let pattern = solver.answer_pattern(guess_index, *answer_index) as usize;
                let weight = weights[*answer_index];
                counts[pattern] += 1;
                masses[pattern] += weight;
                largest_weights[pattern] = largest_weights[pattern].max(weight);
                if weight > 0.0 {
                    weighted_log_sums[pattern] += weight * weight.log2();
                }
            }

            let mut proxy_cost = 1.0;
            let mut worst_non_green_bucket_size = 0usize;
            let mut largest_non_green_bucket_mass = 0.0_f64;
            let mut large_non_green_bucket_count = 0usize;
            let mut dangerous_mass_bucket_count = 0usize;
            let mut non_green_mass_in_large_buckets = 0.0_f64;
            for pattern in 0..super::PATTERN_SPACE {
                if counts[pattern] == 0 {
                    continue;
                }
                let mass = masses[pattern];
                let probability = mass / total_weight;
                let child_proxy = if pattern as u8 == ALL_GREEN_PATTERN {
                    0.0
                } else if counts[pattern] == 1 {
                    1.0
                } else if counts[pattern] <= solver.config.proxy_small_state_lower_bound_threshold {
                    if mass <= 0.0 {
                        0.0
                    } else {
                        1.0 + ((mass - largest_weights[pattern]) / mass)
                    }
                } else {
                    let expected_remaining_floor =
                        (counts[pattern] as f64 / super::PATTERN_SPACE as f64).max(1.0);
                    let entropy_bits = if mass > 0.0 {
                        mass.log2() - (weighted_log_sums[pattern] / mass)
                    } else {
                        0.0
                    };
                    expected_remaining_floor.max((entropy_bits / pattern_space_log).max(1.0))
                };
                proxy_cost += probability * child_proxy;

                if pattern as u8 != ALL_GREEN_PATTERN {
                    worst_non_green_bucket_size = worst_non_green_bucket_size.max(counts[pattern]);
                    largest_non_green_bucket_mass = largest_non_green_bucket_mass.max(probability);
                    if counts[pattern] >= solver.config.trap_size_threshold {
                        large_non_green_bucket_count += 1;
                        non_green_mass_in_large_buckets += probability;
                    }
                    if probability >= solver.config.trap_mass_threshold {
                        dangerous_mass_bucket_count += 1;
                    }
                }
            }

            let bucket_ratio = worst_non_green_bucket_size as f64 / subset.len().max(1) as f64;
            if worst_non_green_bucket_size == subset.len() {
                continue;
            }
            let penalty = (solver.config.lookahead_trap_penalty * largest_non_green_bucket_mass)
                + (solver.config.lookahead_large_bucket_penalty
                    * large_non_green_bucket_count as f64)
                + (solver.config.lookahead_dangerous_mass_penalty
                    * dangerous_mass_bucket_count as f64)
                + (solver.config.lookahead_large_bucket_mass_penalty
                    * non_green_mass_in_large_buckets)
                + (solver.config.lookahead_worst_bucket_ratio_penalty * bucket_ratio);
            best = best.min(proxy_cost + penalty);
        }
        best
    }

    fn slow_lookahead_child_cost(solver: &Solver, subset: &[usize], weights: &[f64]) -> f64 {
        if subset.is_empty() {
            return 0.0;
        }
        if subset.len() <= solver.config.exact_exhaustive_threshold {
            return slow_exact_best_cost(solver, subset, weights, &mut HashMap::new());
        }
        slow_heuristic_reply_cost(solver, subset, weights)
    }

    fn slow_lookahead_root_cost(
        solver: &Solver,
        guess_index: usize,
        subset: &[usize],
        weights: &[f64],
    ) -> f64 {
        let total_weight = subset.iter().map(|index| weights[*index]).sum::<f64>();
        assert!(total_weight.is_finite() && total_weight > 0.0);
        let mut children = vec![Vec::<usize>::new(); super::PATTERN_SPACE];
        let mut masses = [0.0_f64; super::PATTERN_SPACE];
        for answer_index in subset {
            let pattern = solver.answer_pattern(guess_index, *answer_index) as usize;
            children[pattern].push(*answer_index);
            masses[pattern] += weights[*answer_index];
        }

        let mut total_cost = 1.0;
        let mut worst_child_probability = 0.0_f64;
        let mut large_bucket_count = 0usize;
        let mut dangerous_mass_bucket_count = 0usize;
        let mut non_green_mass_in_large_buckets = 0.0_f64;
        for pattern in 0..super::PATTERN_SPACE {
            if children[pattern].is_empty() {
                continue;
            }
            let probability = masses[pattern] / total_weight;
            if masses[pattern] > 0.0 && pattern as u8 != ALL_GREEN_PATTERN {
                let child_value = if children[pattern].as_slice() == subset {
                    f64::INFINITY
                } else {
                    slow_lookahead_child_cost(solver, &children[pattern], weights)
                };
                total_cost += probability * child_value;
            }
            if pattern as u8 != ALL_GREEN_PATTERN {
                worst_child_probability = worst_child_probability.max(probability);
                if children[pattern].len() >= solver.config.trap_size_threshold {
                    large_bucket_count += 1;
                    non_green_mass_in_large_buckets += probability;
                }
                if probability >= solver.config.trap_mass_threshold {
                    dangerous_mass_bucket_count += 1;
                }
            }
        }
        total_cost
            + (solver.config.lookahead_trap_penalty * worst_child_probability)
            + (solver.config.lookahead_large_bucket_penalty * large_bucket_count as f64)
            + (solver.config.lookahead_dangerous_mass_penalty * dangerous_mass_bucket_count as f64)
            + (solver.config.lookahead_large_bucket_mass_penalty * non_green_mass_in_large_buckets)
    }

    fn next_test_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    #[test]
    fn parse_observations_rejects_length_mismatch() {
        let error = Solver::parse_observations(&["crane".into()], &[]).expect_err("must fail");
        assert!(error.to_string().contains("same number"));
    }

    #[test]
    fn absurdle_comparator_prefers_smaller_worst_bucket() {
        let better = AbsurdleSuggestion {
            word: "crane".into(),
            entropy: 2.0,
            largest_bucket_size: 4,
            second_largest_bucket_size: 2,
            multi_answer_bucket_count: 1,
        };
        let worse = AbsurdleSuggestion {
            word: "slate".into(),
            entropy: 3.5,
            largest_bucket_size: 5,
            second_largest_bucket_size: 1,
            multi_answer_bucket_count: 1,
        };
        assert_eq!(
            compare_absurdle_suggestions(&better, &worse),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn absurdle_comparator_breaks_ties_with_second_largest_bucket() {
        let better = AbsurdleSuggestion {
            word: "crane".into(),
            entropy: 2.0,
            largest_bucket_size: 4,
            second_largest_bucket_size: 1,
            multi_answer_bucket_count: 1,
        };
        let worse = AbsurdleSuggestion {
            word: "slate".into(),
            entropy: 2.0,
            largest_bucket_size: 4,
            second_largest_bucket_size: 2,
            multi_answer_bucket_count: 1,
        };
        assert_eq!(
            compare_absurdle_suggestions(&better, &worse),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn forced_opener_comparator_penalizes_four_guess_paths_before_average() {
        let guesses = vec!["crane".to_string(), "slate".to_string()];
        let safer = ForcedOpenerEvaluation {
            guess_index: 0,
            games: 30,
            four_guess_games: 2,
            average_guesses: 3.20,
            p95_guesses: 4,
            max_guesses: 4,
            failures: 0,
        };
        let riskier = ForcedOpenerEvaluation {
            guess_index: 1,
            games: 30,
            four_guess_games: 4,
            average_guesses: 3.18,
            p95_guesses: 4,
            max_guesses: 4,
            failures: 0,
        };
        assert_eq!(
            compare_forced_openers(&safer, &riskier, &guesses),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn stable_opener_switch_rejects_holdout_regressions() {
        let guesses = vec!["crane".to_string(), "slate".to_string()];
        let incumbent_primary = ForcedOpenerEvaluation {
            guess_index: 0,
            games: 30,
            four_guess_games: 4,
            average_guesses: 3.30,
            p95_guesses: 4,
            max_guesses: 4,
            failures: 0,
        };
        let candidate_primary = ForcedOpenerEvaluation {
            guess_index: 1,
            games: 30,
            four_guess_games: 2,
            average_guesses: 3.20,
            p95_guesses: 4,
            max_guesses: 4,
            failures: 0,
        };
        let incumbent_holdout = ForcedOpenerEvaluation {
            guess_index: 0,
            games: 30,
            four_guess_games: 2,
            average_guesses: 3.25,
            p95_guesses: 4,
            max_guesses: 4,
            failures: 0,
        };
        let candidate_holdout = ForcedOpenerEvaluation {
            guess_index: 1,
            games: 30,
            four_guess_games: 5,
            average_guesses: 3.35,
            p95_guesses: 4,
            max_guesses: 4,
            failures: 0,
        };
        assert!(!should_replace_forced_opener(
            &candidate_primary,
            Some(&candidate_holdout),
            &incumbent_primary,
            Some(&incumbent_holdout),
            &guesses,
        ));
    }

    #[test]
    fn absurdle_apply_history_matches_wordle_filtering() {
        let solver = test_solver(&["cigar", "rebut", "sissy"]);
        let pattern = score_guess("cigar", "rebut");
        let absurdle = solver
            .absurdle_apply_history(&[("cigar".to_string(), pattern)])
            .expect("state");
        let wordle = solver
            .apply_history(
                NaiveDate::from_ymd_opt(2026, 3, 9).expect("valid"),
                &[("cigar".to_string(), pattern)],
            )
            .expect("state");
        assert_eq!(absurdle.surviving, wordle.surviving);
    }

    #[test]
    fn target_feedback_matches_expected_fixture() {
        assert_eq!(
            format_feedback_letters(score_guess("lilly", "alley")),
            "ybgbg"
        );
    }

    #[test]
    fn known_absent_letters_ignore_letters_seen_as_present() {
        let observations = vec![("slate".to_string(), 0)];
        let mask = known_absent_letter_mask(&observations);
        assert_eq!(count_masked_letters("crony", mask), 0);
        assert_eq!(count_masked_letters("stare", mask), 4);

        let observations = vec![
            ("slate".to_string(), 0),
            ("crony".to_string(), score_guess("crony", "cigar")),
        ];
        let mask = known_absent_letter_mask(&observations);
        assert_eq!(count_masked_letters("crony", mask), 3);
        assert_eq!(count_masked_letters("cigar", mask), 1);
    }

    #[test]
    fn hard_mode_requires_green_positions_and_yellow_letters() {
        let observations = vec![("crane".to_string(), score_guess("crane", "cigar"))];
        assert_eq!(
            hard_mode_violation(&observations, "chair").expect("must fail"),
            "hard mode forbids A in position 3"
        );
        assert!(hard_mode_violation(&observations, "cigar").is_none());
    }

    #[test]
    fn hard_mode_requires_repeated_revealed_letters() {
        let observations = vec![("added".to_string(), score_guess("added", "dread"))];
        let error = hard_mode_violation(&observations, "tread").expect("must fail");
        assert!(error.contains("2 occurrences of D"));
        assert!(hard_mode_violation(&observations, "dread").is_none());
    }

    #[test]
    fn initial_state_includes_seed_words() {
        let config = PriorConfig::default();
        let answer = AnswerRecord {
            word: "cigar".into(),
            in_seed: true,
            manual_entry: false,
            manual_weight: 1.0,
            history_dates: vec![NaiveDate::from_ymd_opt(2024, 1, 1).expect("valid")],
        };
        let state_weight = crate::model::weight_snapshot(
            &answer,
            &config,
            NaiveDate::from_ymd_opt(2026, 3, 1).expect("valid"),
        );
        assert!(state_weight.final_weight > 0.0);
    }

    #[test]
    fn initial_state_keeps_recent_zero_weight_answers_as_tiny_fallbacks() {
        let guesses = vec!["noisy".to_string()];
        let answers = vec![AnswerRecord {
            word: "noisy".to_string(),
            in_seed: false,
            manual_entry: false,
            manual_weight: 1.0,
            history_dates: vec![NaiveDate::from_ymd_opt(2025, 9, 14).expect("valid")],
        }];
        let fixture = crate::test_support::TestDirectory::new("solver-fixture");
        let pattern_root = fixture.path().to_path_buf();
        let _ = std::fs::remove_dir_all(&pattern_root);
        std::fs::create_dir_all(&pattern_root).expect("pattern root");
        let pattern_table =
            PatternTable::load_or_build_at(&pattern_root.join("pattern.bin"), &guesses, &answers)
                .expect("pattern table");
        let config = PriorConfig {
            cooldown_days: 365,
            cooldown_floor: 0.0,
            recovery: crate::predictive::RecoveryPolicy {
                mode: RecoveryMode::EpsilonRepair,
                ..crate::predictive::RecoveryPolicy::default()
            },
            ..PriorConfig::default()
        };
        let solver = Solver {
            config,
            mode: WeightMode::Weighted,
            variant: ModelVariant::SeedPlusHistory,
            data: std::sync::Arc::new(crate::solver::SolverData::new(
                guesses.clone(),
                answers,
                guesses.len(),
                Vec::new(),
                pattern_table,
                guesses
                    .iter()
                    .enumerate()
                    .map(|(index, guess)| (guess.clone(), index))
                    .collect::<HashMap<_, _>>(),
            )),
            artifact_dir: pattern_root.join("predictive"),
            session_opener_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_reply_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_third_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            identity_cache: Default::default(),
            test_fixture: Some(std::sync::Arc::new(fixture)),
        };
        let state = solver.initial_state(NaiveDate::from_ymd_opt(2026, 3, 10).expect("valid"));
        assert_eq!(state.surviving.len(), 1);
        assert!(state.total_weight > 0.0);
        assert!(state.weights[0] > 0.0);
        assert!(state.weights[0] < 0.001);
    }

    #[test]
    fn solve_by_three_coverage_counts_green_and_one_final_guess_per_bucket() {
        let solver = test_solver(&["cigar", "rebut", "adieu"]);
        let weights = [0.5, 0.5, 0.0];
        for guess in 0..3 {
            let coverage = solver
                .three_solve_coverage_for_guess(guess, &[0, 1], &weights, 1.0)
                .expect("coverage");
            assert_eq!(coverage.mass, 1.0);
        }
        let cluster = test_solver(&["bound", "hound", "mound", "pound", "wound", "whomp"]);
        let weights = [0.8, 0.05, 0.05, 0.05, 0.05, 0.0];
        let subset = [0, 1, 2, 3, 4];
        let answer = cluster
            .three_solve_coverage_for_guess(0, &subset, &weights, 1.0)
            .expect("answer");
        let probe = cluster
            .three_solve_coverage_for_guess(5, &subset, &weights, 1.0)
            .expect("probe");
        assert!((answer.mass - 0.85).abs() < 1e-12);
        assert!((probe.mass - 1.0).abs() < 1e-12);
        assert_eq!(answer.uncovered_answers, 3);
        assert_eq!(probe.uncovered_answers, 0);
    }

    #[test]
    fn fixed_posterior_conditions_without_repair_or_tail_activation() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy"]);
        solver.data_mut().primary_answer_count = 1;
        solver.config.fallback_prior_mass = 0.2;
        let date = NaiveDate::from_ymd_opt(2026, 3, 10).expect("date");
        let initial = solver.fixed_posterior_state(date).expect("posterior");
        assert_eq!(initial.surviving, vec![0, 1, 2]);
        assert_eq!(initial.weights, vec![0.8, 0.1, 0.1]);
        assert!(initial.fallback_surviving.is_empty());
        for target in ["rebut", "sissy"] {
            let mut state = initial.clone();
            solver
                .apply_feedback(&mut state, "cigar", score_guess("cigar", target))
                .expect("condition");
            assert_eq!(state.weights, initial.weights);
            assert_eq!(state.recovery_mode_used, None);
            assert!(
                (state.total_weight
                    - state
                        .surviving
                        .iter()
                        .map(|index| initial.weights[*index])
                        .sum::<f64>())
                .abs()
                    < 1e-12
            );
        }
        solver.mode = WeightMode::EmpiricalFrequency;
        let empty_core = solver.fixed_posterior_state(date).expect("empty core");
        assert!(
            empty_core
                .weights
                .iter()
                .all(|weight| (*weight - 1.0 / 3.0).abs() < 1e-12)
        );
        solver.mode = WeightMode::Weighted;
        solver.data_mut().answers[0].manual_weight = 0.0;
        let manual_zero = solver
            .fixed_posterior_state(date)
            .expect("manual zero becomes tail");
        assert!(manual_zero.weights.iter().all(|weight| *weight > 0.0));
        let mut invalid = initial.clone();
        assert!(solver.apply_feedback(&mut invalid, "cigar", 243).is_err());
        assert_eq!(invalid.surviving, initial.surviving);
    }

    #[test]
    fn forced_prefix_and_normal_simulation_share_dormant_support_and_turn_limit() {
        let mut solver = test_solver(&["cigar", "rebut"]);
        solver.data_mut().primary_answer_count = 1;
        let date = NaiveDate::from_ymd_opt(2026, 3, 11).expect("date");
        let as_of = date.pred_opt().expect("cutoff");
        let forced = [("cigar".to_string(), 0)];
        let detailed = solver
            .solve_target_with_forced_prefix("rebut", as_of, date, &forced, 1)
            .expect("detailed");
        let score = solver
            .score_target_with_forced_prefix("rebut", as_of, date, &forced)
            .expect("score");
        assert!(detailed.solved);
        assert_eq!(
            detailed
                .steps
                .iter()
                .map(|step| step.guess.as_str())
                .collect::<Vec<_>>(),
            vec!["cigar", "rebut"]
        );
        assert_eq!(score.guesses, detailed.steps.len());
        assert_eq!(score.solved, detailed.solved);
        let ordinary = solver
            .solve_target_from_state_detailed(
                "rebut",
                as_of,
                date,
                1,
                super::PredictiveBookUsage::None,
            )
            .expect("ordinary");
        let empty_prefix = solver
            .solve_target_with_forced_prefix("rebut", as_of, date, &[], 1)
            .expect("empty prefix");
        assert_eq!(
            ordinary
                .steps
                .iter()
                .map(|step| &step.guess)
                .collect::<Vec<_>>(),
            empty_prefix
                .steps
                .iter()
                .map(|step| &step.guess)
                .collect::<Vec<_>>()
        );
        let opening = solver
            .solve_target_with_forced_opening("rebut", as_of, date, "cigar", 1)
            .expect("forced opening");
        assert_eq!(opening.solved, detailed.solved);
        assert_eq!(opening.steps.len(), detailed.steps.len());
        let exhausted = solver
            .solve_target_with_forced_prefix(
                "rebut",
                as_of,
                date,
                &vec![("cigar".to_string(), 0); 6],
                1,
            )
            .expect("six forced attempts");
        assert!(!exhausted.solved);
        assert_eq!(exhausted.steps.len(), 6);
        let gap = solver
            .solve_target_with_forced_prefix("humph", as_of, date, &[], 1)
            .expect("uncovered answer");
        assert!(gap.steps.is_empty() && !gap.solved);
        let runs = [
            &ordinary,
            &empty_prefix,
            &detailed,
            &opening,
            &exhausted,
            &gap,
        ];
        let outcomes = runs
            .iter()
            .map(|run| {
                if run.steps.is_empty() {
                    crate::experiments::GameOutcome::coverage_gap(run.date)
                } else if run.solved {
                    crate::experiments::GameOutcome::solved(run.date, run.steps.len())
                } else {
                    crate::experiments::GameOutcome::unsolved(run.date, run.steps.len())
                }
            })
            .collect::<Vec<_>>();
        let mut counts = (0, 0, 0);
        let mut penalized_total = 0.0;
        // These are different policies on one date, not a chronological game series.
        for (run, outcome) in runs.iter().zip(&outcomes) {
            let metrics = crate::experiments::summarize_predictive_outcomes(
                std::slice::from_ref(outcome),
                7.0,
                crate::experiments::BootstrapConfig {
                    resamples: 16,
                    block_length: 1,
                    seed: 7,
                },
            )
            .expect("one simulation's outcome totals");
            assert_eq!(metrics.scheduled_games, 1);
            assert_eq!(metrics.solved_games, usize::from(run.solved));
            assert_eq!(metrics.coverage_gaps, usize::from(run.steps.is_empty()));
            assert_eq!(
                metrics.unsolved_games,
                usize::from(!run.solved && !run.steps.is_empty())
            );
            assert_eq!(
                metrics.solved_in_guess_counts.iter().sum::<usize>(),
                metrics.solved_games
            );
            counts.0 += metrics.solved_games;
            counts.1 += metrics.unsolved_games;
            counts.2 += metrics.coverage_gaps;
            penalized_total += metrics.all_game_penalized_mean_guesses;
        }
        assert_eq!(counts, (4, 1, 1));
        assert_eq!(counts.0 + counts.1 + counts.2, runs.len());
        let solved_attempts = runs
            .iter()
            .filter(|run| run.solved)
            .map(|run| run.steps.len())
            .sum::<usize>();
        assert_eq!(penalized_total, (solved_attempts + 14) as f64);
        assert!(
            solver
                .solve_target_with_forced_prefix(
                    "rebut",
                    as_of,
                    date,
                    &vec![("cigar".to_string(), 0); 7],
                    1
                )
                .is_err()
        );
    }

    #[test]
    fn mixed_support_feedback_can_recover_a_zero_mass_candidate() {
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 10).expect("date");
        let mut solver = test_solver(&["cigar", "rebut"]);
        solver.config.recovery.mode = RecoveryMode::EpsilonRepair;
        solver.mode = WeightMode::Weighted;
        solver.config.cooldown_floor = 0.0;
        solver.config.cooldown_days = 365;
        solver.data_mut().answers[0].history_dates = vec![as_of];

        let initial = solver.initial_state(as_of);
        assert_eq!(initial.surviving.len(), 2);
        assert!(initial.modeled_weights[0] == 0.0);
        assert!(initial.modeled_weights[1] > 0.0);

        let mut repaired = initial.clone();
        solver
            .apply_feedback(&mut repaired, "cigar", score_guess("cigar", "cigar"))
            .expect("epsilon repair");
        assert_eq!(repaired.surviving, vec![0]);
        assert_eq!(
            repaired.recovery_mode_used,
            Some(RecoveryMode::EpsilonRepair)
        );
        assert!(repaired.total_weight > 0.0);

        solver.config.recovery.mode = RecoveryMode::UniformOverSupport;
        let mut uniform = initial.clone();
        solver
            .apply_feedback(&mut uniform, "cigar", score_guess("cigar", "cigar"))
            .expect("uniform repair");
        assert_eq!(
            uniform.recovery_mode_used,
            Some(RecoveryMode::UniformOverSupport)
        );

        solver.config.recovery.mode = RecoveryMode::Strict;
        let mut strict = initial;
        assert!(
            solver
                .apply_feedback(&mut strict, "cigar", score_guess("cigar", "cigar"))
                .is_err()
        );
    }

    #[test]
    fn inconsistent_primary_feedback_activates_dormant_fallback_support() {
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 10).expect("date");
        let mut solver = test_solver(&["cigar", "rebut"]);
        solver.data_mut().primary_answer_count = 1;
        let mut state = solver.initial_state(as_of);
        assert_eq!(state.surviving, vec![0]);
        assert_eq!(state.fallback_surviving, vec![1]);

        solver
            .apply_feedback(&mut state, "cigar", score_guess("cigar", "rebut"))
            .expect("activate fallback");
        assert_eq!(state.surviving, vec![1]);
        assert!(state.fallback_surviving.is_empty());
        assert_eq!(
            state.recovery_mode_used,
            Some(RecoveryMode::UniformOverSupport)
        );
        assert!(state.total_weight > 0.0);
    }

    #[test]
    fn future_history_only_primary_answer_is_dormant_support_before_first_seen() {
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 10).expect("date");
        let mut solver = test_solver(&["cigar", "rebut"]);
        solver.data_mut().answers[1].in_seed = false;
        solver.data_mut().answers[1].history_dates =
            vec![NaiveDate::from_ymd_opt(2026, 3, 11).expect("future date")];

        let state = solver.initial_state(as_of);
        assert_eq!(state.surviving, vec![0]);
        assert_eq!(state.fallback_surviving, vec![1]);
        assert_eq!(state.modeled_weights[1], 0.0);
    }

    #[test]
    fn dormant_primary_and_secondary_answers_remain_index_sorted() {
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 10).expect("date");
        let mut solver = test_solver(&["cigar", "rebut", "sissy"]);
        solver.data_mut().primary_answer_count = 2;
        solver.data_mut().answers[0].in_seed = false;

        let state = solver.initial_state(as_of);

        assert_eq!(state.surviving, vec![1]);
        assert_eq!(state.fallback_surviving, vec![0, 2]);
    }

    #[test]
    fn two_tier_fallback_splits_mass_and_preserves_ratio_on_core_exhaustion() {
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 10).expect("date");
        // 0: core seed ("cigar"), 1: future history-only in Tier 1 ("humph"),
        // 2: unlisted Tier 1 ("balsa"), 3..=4: unlisted Tier 2 ("xylyl", "qophs")
        let mut solver = test_solver(&["cigar", "humph", "balsa", "xylyl", "qophs"]);
        {
            let mut data = solver.data_mut();
            data.primary_answer_count = 2;
            data.answers[1].in_seed = false;
            data.answers[1].history_dates =
                vec![NaiveDate::from_ymd_opt(2026, 3, 15).expect("future date")];
            data.fallback_tier_mask = Some(vec![false, true, true, false, false]);
            data.fallback_tier_fingerprint = Some("test-tier-fp".to_string());
        }
        solver.config.fallback_prior_mass = 0.2;
        solver.config.fallback_activation_threshold = 0;
        solver.config.recovery.mode = RecoveryMode::UniformOverSupport;
        solver.config.fallback_tier = Some(crate::config::FallbackTierConfig {
            words_path: std::path::PathBuf::from("tier1.txt"),
            tier_mass_share: 0.9,
            preserve_on_core_exhaustion: true,
            primary_mass_share: None,
            promote_after_first_turn: true,
        });

        let initial = solver.initial_state(as_of);
        assert_eq!(initial.surviving, vec![0]);
        assert_eq!(initial.fallback_surviving, vec![1, 2, 3, 4]);
        // Equal counts (2 vs 2) with 90/10 share => 9x per-word weight ratio.
        assert!((initial.recovery_weights[1] - initial.recovery_weights[2]).abs() < 1e-12);
        assert!((initial.recovery_weights[3] - initial.recovery_weights[4]).abs() < 1e-12);
        assert!((initial.recovery_weights[1] / initial.recovery_weights[3] - 9.0).abs() < 1e-9);
        let fallback_sum: f64 = initial
            .fallback_surviving
            .iter()
            .map(|i| initial.recovery_weights[*i])
            .sum();
        let expected_fallback_sum = initial.modeled_total_weight * (0.2 / 0.8);
        assert!((fallback_sum - expected_fallback_sum).abs() < 1e-12);

        // Exhaust core ("cigar") using a pattern that matches none of "cigar" but matches "humph" & "xylyl"?
        // Guess "cigar" against "humph" gives 00000, which also matches "xylyl" (no c,i,g,a,r).
        let mut exhausted = initial.clone();
        solver
            .apply_feedback(&mut exhausted, "cigar", score_guess("cigar", "humph"))
            .expect("exhaust core into two-tier fallback");
        assert!(exhausted.fallback_active);
        assert!(exhausted.surviving.contains(&1));
        assert!(exhausted.surviving.contains(&3));
        assert!(!exhausted.surviving.contains(&0));
        assert!((exhausted.total_weight - 1.0).abs() < 1e-12);
        assert!((exhausted.weights[1] / exhausted.weights[3] - 9.0).abs() < 1e-9);

        // With preserve_on_core_exhaustion = false, UniformOverSupport flattens the survivors.
        solver
            .config
            .fallback_tier
            .as_mut()
            .expect("tier")
            .preserve_on_core_exhaustion = false;
        let mut flattened = initial;
        solver
            .apply_feedback(&mut flattened, "cigar", score_guess("cigar", "humph"))
            .expect("exhaust core flattened");
        assert!((flattened.weights[1] - flattened.weights[3]).abs() < 1e-12);

        // Fixed-belief freezing also respects the two-tier tail weights.
        solver
            .config
            .fallback_tier
            .as_mut()
            .expect("tier")
            .preserve_on_core_exhaustion = true;
        let frozen = solver
            .fixed_posterior_state(as_of)
            .expect("fixed posterior");
        assert!((frozen.weights[1] / frozen.weights[3] - 9.0).abs() < 1e-9);
        let tail_total: f64 = [1, 2, 3, 4].iter().map(|i| frozen.weights[*i]).sum();
        assert!((tail_total - 0.2).abs() < 1e-12);
    }

    #[test]
    fn primary_tier1_promotion_moves_tier1_to_primary_and_keeps_tier2_dormant() {
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 10).expect("date");
        // 0: core seed ("cigar"), 1: future history-only Tier 1 ("humph"),
        // 2: unlisted Tier 1 ("balsa"), 3..=4: unlisted Tier 2 ("xylyl", "qophs")
        let mut solver = test_solver(&["cigar", "humph", "balsa", "xylyl", "qophs"]);
        {
            let mut data = solver.data_mut();
            data.primary_answer_count = 2;
            data.answers[1].in_seed = false;
            data.answers[1].history_dates =
                vec![NaiveDate::from_ymd_opt(2026, 3, 15).expect("future date")];
            data.fallback_tier_mask = Some(vec![false, true, true, false, false]);
            data.fallback_tier_fingerprint = Some("test-primary-tier-fp".to_string());
        }
        // Immediate Turn-1 promotion (`promote_after_first_turn = false`):
        solver.config.fallback_tier = Some(crate::config::FallbackTierConfig {
            words_path: std::path::PathBuf::from("tier1.txt"),
            tier_mass_share: 0.9,
            preserve_on_core_exhaustion: true,
            primary_mass_share: Some(0.1),
            promote_after_first_turn: false,
        });

        let initial = solver.initial_state(as_of);
        assert_eq!(initial.surviving, vec![0, 1, 2]);
        assert_eq!(initial.fallback_surviving, vec![3, 4]);
        let tier1_mass = initial.weights[1] + initial.weights[2];
        assert!((tier1_mass / initial.total_weight - 0.1).abs() < 1e-12);
        assert!((initial.weights[1] - initial.weights[2]).abs() < 1e-12);
        assert!(initial.recovery_weights[3] > 0.0);
        assert!(initial.recovery_weights[3] < initial.weights[1]);

        // Default post-Turn-1 promotion (`promote_after_first_turn = true`):
        // Turn 1 keeps only core in `surviving`, then first `apply_feedback` promotes Tier 1
        // while keeping Tier 2 dormant in `fallback_surviving`.
        solver.config.fallback_activation_threshold = 0;
        solver
            .config
            .fallback_tier
            .as_mut()
            .expect("tier")
            .promote_after_first_turn = true;
        let mut deferred = solver.initial_state(as_of);
        assert_eq!(deferred.surviving, vec![0]);
        assert_eq!(deferred.fallback_surviving, vec![1, 2, 3, 4]);
        solver
            .apply_feedback(&mut deferred, "cigar", score_guess("cigar", "humph"))
            .expect("promote Tier-1 after Turn 1");
        // "humph" (Tier 1) is promoted into surviving; "xylyl" (Tier 2) stays dormant!
        assert_eq!(deferred.surviving, vec![1]);
        assert!(deferred.fallback_surviving.contains(&3));
        assert!(!deferred.fallback_active);
        assert!(deferred.weights[1] > 0.0);
    }

    #[test]
    fn effective_mass_routing_promotes_heavy_core_to_pooled_exact_without_exhaustive_blowup() {
        let mut config = PriorConfig {
            exact_threshold: 4,
            exact_exhaustive_threshold: 2,
            lookahead_threshold: 6,
            effective_routing: Some(crate::config::EffectiveRoutingConfig {
                mass_coverage: 0.95,
                raw_survivor_cap: 12,
            }),
            ..PriorConfig::default()
        };
        let mut weights = vec![0.0; 10];
        weights[0] = 10.0;
        weights[1] = 10.0;
        for w in weights.iter_mut().skip(2) {
            *w = 0.05; // 8 cooled-down words carry 0.4 / 20.4 = 1.96% total mass
        }
        let state = super::SolveState {
            condition_only: false,
            surviving: (0..10).collect(),
            fallback_surviving: Vec::new(),
            fallback_active: false,
            modeled_weights: weights.clone(),
            recovery_weights: weights.clone(),
            total_weight: weights.iter().sum(),
            modeled_total_weight: weights.iter().sum(),
            weights,
            recovery_mode_used: None,
        };
        let calm = StateDangerAssessment {
            danger_score: 0.0,
            dangerous_lookahead: false,
            dangerous_exact: false,
        };

        assert_eq!(super::search::effective_survivor_count(&state, 0.95), 2);
        assert_eq!(
            super::search::predictive_search_mode_for_state(&config, &state, calm),
            PredictiveSearchMode::Exact(ExactSuggestionMode::Pooled)
        );

        // Respect fallback_active: never promote large merged fallback states into Exact(Pooled).
        let mut fallback_state = state.clone();
        fallback_state.fallback_active = true;
        assert_eq!(
            super::search::predictive_search_mode_for_state(&config, &fallback_state, calm),
            PredictiveSearchMode::ProxyOnly
        );

        // Respect raw_survivor_cap: above cap, fall back to standard raw routing (ProxyOnly here).
        config.effective_routing.as_mut().unwrap().raw_survivor_cap = 8;
        assert_eq!(
            super::search::predictive_search_mode_for_state(&config, &state, calm),
            PredictiveSearchMode::ProxyOnly
        );

        // Disabled (None): matches standard raw routing.
        config.effective_routing = None;
        assert_eq!(
            super::search::predictive_search_mode_for_state(&config, &state, calm),
            PredictiveSearchMode::ProxyOnly
        );
    }

    #[test]
    fn packed_exact_and_lookahead_match_unpacked_costs_with_fallback_answers() {
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 10).expect("date");
        let words = [
            "cigar", "rebut", "sissy", "humph", "awake", "blush", "focal", "evade", "naval",
            "serve", "heath", "dwarf", "model", "karma", "stink", "grade", "quiet", "bench",
        ];
        let mut solver = test_solver(&words);
        {
            let mut data = solver.data_mut();
            // Last 4 answers live outside primary_answer_count (scored via score_guess_bytes).
            data.primary_answer_count = words.len() - 4;
            for i in data.primary_answer_count..words.len() {
                data.answers[i].in_seed = false;
            }
        }
        solver.config.exact_exhaustive_threshold = 4;
        solver.config.exact_threshold = 18;
        solver.config.fallback_activation_threshold = 20;
        let mut state = solver.initial_state(as_of);
        // Merge fallback answers directly into surviving to exercise mixed primary+fallback packing.
        state.surviving.append(&mut state.fallback_surviving);
        state.surviving.sort_unstable();
        for (slot, &idx) in state.surviving.iter().enumerate() {
            state.weights[idx] = 1.0 + (slot as f64) * 0.07;
        }
        state.total_weight = state.surviving.iter().map(|&i| state.weights[i]).sum();

        let packed =
            super::PackedSubsetPatterns::build(&solver, &state.surviving, &state.weights, &|| {
                false
            })
            .expect("build packed")
            .expect("packed present");
        let slots = (0..packed.len() as u16).collect::<Vec<_>>();
        let candidates = (0..solver.guesses.len()).collect::<Vec<_>>();

        // Compare packed vs unpacked exact root evaluation.
        let (packed_exact, packed_used_pool) = solver
            .evaluate_exact_roots_packed_controlled(
                &packed,
                &slots,
                candidates.clone(),
                true,
                5,
                &|| false,
            )
            .expect("packed exact");
        let mut unpacked_memo = PredictiveMemoMap::default();
        let mut unpacked_scratch = ExactSearchScratch::new();
        for &g in &candidates {
            if let Some(packed_cost) = packed_exact[g] {
                let unpacked_cost = solver
                    .exact_cost_for_guess_controlled(
                        g,
                        super::ExactCostContext {
                            subset: &state.surviving,
                            weights: &state.weights,
                            memo: &mut unpacked_memo,
                            best_bound: f64::INFINITY,
                            scratch: &mut unpacked_scratch,
                            depth: 0,
                        },
                        &|| false,
                    )
                    .expect("unpacked exact");
                assert!(
                    (packed_cost - unpacked_cost).abs() < 1e-12,
                    "guess {} mismatch: packed={packed_cost} unpacked={unpacked_cost}",
                    solver.guesses[g]
                );
            }
        }
        assert_eq!(packed_used_pool, unpacked_scratch.used_candidate_pool);

        // Compare packed vs unpacked lookahead root evaluation.
        let mut packed_lookahead = vec![None; solver.guesses.len()];
        solver
            .evaluate_lookahead_roots_packed_controlled(
                &packed,
                &slots,
                &candidates,
                false,
                &mut packed_lookahead,
                &|| false,
            )
            .expect("packed lookahead");
        let mut la_exact_memo = PredictiveMemoMap::default();
        let mut la_scratch = ExactSearchScratch::new();
        let mut la_memo = PredictiveMemoMap::default();
        for &g in &candidates {
            let unpacked_cost = solver
                .lookahead_cost_for_guess(
                    g,
                    super::LookaheadCostContext {
                        subset: &state.surviving,
                        weights: &state.weights,
                        expanded: false,
                        exact_memo: &mut la_exact_memo,
                        exact_scratch: &mut la_scratch,
                        lookahead_memo: &mut la_memo,
                    },
                )
                .expect("unpacked lookahead");
            let packed_cost = packed_lookahead[g].expect("packed lookahead present");
            assert!(
                (packed_cost - unpacked_cost).abs() < 1e-12,
                "lookahead guess {} mismatch: packed={packed_cost} unpacked={unpacked_cost}",
                solver.guesses[g]
            );
        }
    }

    #[test]
    fn empirical_frequency_keeps_unseen_seed_answers_in_recoverable_support() {
        let mut solver = test_solver(&["cigar", "rebut"]);
        solver.mode = WeightMode::EmpiricalFrequency;

        let state = solver.initial_state(NaiveDate::from_ymd_opt(2026, 3, 10).expect("date"));

        assert_eq!(state.surviving, vec![0, 1]);
        assert!(state.fallback_surviving.is_empty());
        assert_eq!(
            state.recovery_mode_used,
            Some(RecoveryMode::UniformOverSupport)
        );
        assert!(state.total_weight > 0.0);
    }

    #[test]
    fn predictive_manifest_changes_for_same_count_inputs_and_history_mutations() {
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 10).expect("date");
        let base = test_solver(&["cigar", "rebut", "sissy"]);
        let base_identity = base.predictive_book_identity(as_of);

        let mut changed_guess = base.clone();
        changed_guess.data_mut().guesses[0] = "humph".to_string();
        assert_ne!(
            base_identity.model_manifest_hash,
            changed_guess
                .predictive_book_identity(as_of)
                .model_manifest_hash
        );

        let mut changed_answer = base.clone();
        changed_answer.data_mut().answers[0].word = "humph".to_string();
        assert_ne!(
            base_identity.model_manifest_hash,
            changed_answer
                .predictive_book_identity(as_of)
                .model_manifest_hash
        );

        let mut changed_history = base;
        changed_history
            .data_mut()
            .history_dates
            .push(NytDailyEntry {
                id: Some(99),
                solution: "cigar".to_string(),
                print_date: as_of,
                days_since_launch: Some(99),
                editor: Some("fixture".to_string()),
            });
        assert_ne!(
            base_identity.model_manifest_hash,
            changed_history
                .predictive_book_identity(as_of)
                .model_manifest_hash
        );
    }

    #[test]
    fn suggestions_for_history_populates_session_opener_cache_without_disk_books() {
        let guesses = vec![
            "cigar".to_string(),
            "rebut".to_string(),
            "sissy".to_string(),
        ];
        let answers = guesses
            .iter()
            .map(|word| AnswerRecord {
                word: word.clone(),
                in_seed: true,
                manual_entry: false,
                manual_weight: 1.0,
                history_dates: Vec::new(),
            })
            .collect::<Vec<_>>();
        let fixture = crate::test_support::TestDirectory::new("solver-fixture");
        let pattern_root = fixture.path().to_path_buf();
        let _ = std::fs::remove_dir_all(&pattern_root);
        std::fs::create_dir_all(&pattern_root).expect("pattern root");
        let pattern_table =
            PatternTable::load_or_build_at(&pattern_root.join("pattern.bin"), &guesses, &answers)
                .expect("pattern table");
        let config = PriorConfig {
            session_window_days: 1,
            search_policy_mode: SearchPolicyMode::ProxyOnly,
            ..PriorConfig::default()
        };
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 9).expect("valid");
        let solver = Solver {
            config,
            mode: WeightMode::Weighted,
            variant: ModelVariant::SeedPlusHistory,
            data: std::sync::Arc::new(crate::solver::SolverData::new(
                guesses.clone(),
                answers,
                guesses.len(),
                vec![NytDailyEntry {
                    id: Some(1),
                    solution: "cigar".to_string(),
                    print_date: as_of,
                    days_since_launch: Some(1),
                    editor: None,
                }],
                pattern_table,
                guesses
                    .iter()
                    .enumerate()
                    .map(|(index, guess)| (guess.clone(), index))
                    .collect::<HashMap<_, _>>(),
            )),
            artifact_dir: pattern_root.join("predictive"),
            session_opener_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_reply_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_third_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            identity_cache: Default::default(),
            test_fixture: Some(std::sync::Arc::new(fixture)),
        };
        assert_eq!(
            solver
                .session_opener_cache
                .lock()
                .expect("session opener cache")
                .len(),
            0
        );
        let suggestions = solver
            .suggestions_for_history(as_of, &[], 1)
            .expect("session suggestions");
        assert!(!suggestions.is_empty());
        assert_eq!(
            solver
                .session_opener_cache
                .lock()
                .expect("session opener cache")
                .len(),
            1
        );
    }

    #[test]
    fn suggestions_for_history_populates_session_reply_cache_without_disk_books() {
        let guesses = vec![
            "cigar".to_string(),
            "rebut".to_string(),
            "sissy".to_string(),
            "humph".to_string(),
        ];
        let answers = guesses
            .iter()
            .map(|word| AnswerRecord {
                word: word.clone(),
                in_seed: true,
                manual_entry: false,
                manual_weight: 1.0,
                history_dates: Vec::new(),
            })
            .collect::<Vec<_>>();
        let fixture = crate::test_support::TestDirectory::new("solver-fixture");
        let pattern_root = fixture.path().to_path_buf();
        let _ = std::fs::remove_dir_all(&pattern_root);
        std::fs::create_dir_all(&pattern_root).expect("pattern root");
        let pattern_table =
            PatternTable::load_or_build_at(&pattern_root.join("pattern.bin"), &guesses, &answers)
                .expect("pattern table");
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 9).expect("valid");
        let solver = Solver {
            config: PriorConfig {
                search_policy_mode: SearchPolicyMode::ProxyOnly,
                ..PriorConfig::default()
            },
            mode: WeightMode::Weighted,
            variant: ModelVariant::SeedPlusHistory,
            data: std::sync::Arc::new(crate::solver::SolverData::new(
                guesses.clone(),
                answers,
                guesses.len(),
                vec![NytDailyEntry {
                    id: Some(1),
                    solution: "rebut".to_string(),
                    print_date: as_of,
                    days_since_launch: Some(1),
                    editor: None,
                }],
                pattern_table,
                guesses
                    .iter()
                    .enumerate()
                    .map(|(index, guess)| (guess.clone(), index))
                    .collect::<HashMap<_, _>>(),
            )),
            artifact_dir: pattern_root.join("predictive"),
            session_opener_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_reply_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_third_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            identity_cache: Default::default(),
            test_fixture: Some(std::sync::Arc::new(fixture)),
        };
        let feedback = score_guess("cigar", "rebut");
        let suggestions = solver
            .suggestions_for_history(as_of, &[("cigar".to_string(), feedback)], 1)
            .expect("session reply suggestions");
        assert!(!suggestions.is_empty());
        assert_eq!(
            solver
                .session_reply_cache
                .lock()
                .expect("session reply cache")
                .len(),
            1
        );
    }

    #[test]
    fn suggestions_for_history_populates_session_third_cache_without_disk_books() {
        let guesses = vec![
            "cigar".to_string(),
            "rebut".to_string(),
            "sissy".to_string(),
            "humph".to_string(),
            "awake".to_string(),
        ];
        let answers = guesses
            .iter()
            .map(|word| AnswerRecord {
                word: word.clone(),
                in_seed: true,
                manual_entry: false,
                manual_weight: 1.0,
                history_dates: Vec::new(),
            })
            .collect::<Vec<_>>();
        let fixture = crate::test_support::TestDirectory::new("solver-fixture");
        let pattern_root = fixture.path().to_path_buf();
        let _ = std::fs::remove_dir_all(&pattern_root);
        std::fs::create_dir_all(&pattern_root).expect("pattern root");
        let pattern_table =
            PatternTable::load_or_build_at(&pattern_root.join("pattern.bin"), &guesses, &answers)
                .expect("pattern table");
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 9).expect("valid");
        let solver = Solver {
            config: PriorConfig {
                search_policy_mode: SearchPolicyMode::ProxyOnly,
                ..PriorConfig::default()
            },
            mode: WeightMode::Weighted,
            variant: ModelVariant::SeedPlusHistory,
            data: std::sync::Arc::new(crate::solver::SolverData::new(
                guesses.clone(),
                answers,
                guesses.len(),
                vec![NytDailyEntry {
                    id: Some(1),
                    solution: "humph".to_string(),
                    print_date: as_of,
                    days_since_launch: Some(1),
                    editor: None,
                }],
                pattern_table,
                guesses
                    .iter()
                    .enumerate()
                    .map(|(index, guess)| (guess.clone(), index))
                    .collect::<HashMap<_, _>>(),
            )),
            artifact_dir: pattern_root.join("predictive"),
            session_opener_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_reply_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_third_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            identity_cache: Default::default(),
            test_fixture: Some(std::sync::Arc::new(fixture)),
        };
        let first_feedback = score_guess("cigar", "humph");
        let second_feedback = score_guess("rebut", "humph");
        let suggestions = solver
            .suggestions_for_history(
                as_of,
                &[
                    ("cigar".to_string(), first_feedback),
                    ("rebut".to_string(), second_feedback),
                ],
                1,
            )
            .expect("session third suggestions");
        assert!(!suggestions.is_empty());
        assert_eq!(
            solver
                .session_third_cache
                .lock()
                .expect("session third cache")
                .len(),
            1
        );
    }

    #[test]
    fn cached_predictive_choice_reads_third_turn_from_disk_book() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let as_of = NaiveDate::from_ymd_opt(2026, 3, 9).expect("valid");
        let opener_pattern = score_guess("cigar", "humph");
        let reply_pattern = score_guess("rebut", "humph");
        let artifact = PredictiveReplyBookArtifact {
            identity: solver.predictive_book_identity(as_of),
            opener: "cigar".to_string(),
            replies: vec![PredictiveReplyEntry {
                feedback_pattern: opener_pattern,
                reply: "rebut".to_string(),
                surviving_answers: 2,
                proxy_cost: None,
                lookahead_cost: None,
                exact_cost: None,
                third_replies: vec![PredictiveThirdReplyEntry {
                    second_feedback_pattern: reply_pattern,
                    reply: "sissy".to_string(),
                    surviving_answers: 2,
                    proxy_cost: None,
                    lookahead_cost: None,
                    exact_cost: None,
                }],
            }],
        };
        write_predictive_artifact(&solver.reply_book_artifact_path(as_of), &artifact)
            .expect("write reply book");

        let choice = solver.cached_predictive_choice(
            as_of,
            &[
                ("cigar".to_string(), opener_pattern),
                ("rebut".to_string(), reply_pattern),
            ],
            false,
            &|| false,
        );
        assert_eq!(
            choice.unwrap().map(|choice| choice.word),
            Some("sissy".to_string())
        );
    }

    #[test]
    fn cached_predictive_choice_reads_recent_reply_and_third_turn_book() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let artifact_date = NaiveDate::from_ymd_opt(2026, 3, 9).expect("valid");
        let request_date = NaiveDate::from_ymd_opt(2026, 3, 16).expect("valid");
        let opener_pattern = score_guess("cigar", "humph");
        let reply_pattern = score_guess("rebut", "humph");
        let artifact = PredictiveReplyBookArtifact {
            identity: solver.predictive_book_identity(artifact_date),
            opener: "cigar".to_string(),
            replies: vec![PredictiveReplyEntry {
                feedback_pattern: opener_pattern,
                reply: "rebut".to_string(),
                surviving_answers: 2,
                proxy_cost: None,
                lookahead_cost: None,
                exact_cost: None,
                third_replies: vec![PredictiveThirdReplyEntry {
                    second_feedback_pattern: reply_pattern,
                    reply: "sissy".to_string(),
                    surviving_answers: 2,
                    proxy_cost: None,
                    lookahead_cost: None,
                    exact_cost: None,
                }],
            }],
        };
        write_predictive_artifact(&solver.reply_book_artifact_path(artifact_date), &artifact)
            .expect("write recent reply book");

        let reply = solver.cached_predictive_choice(
            request_date,
            &[("cigar".to_string(), opener_pattern)],
            false,
            &|| false,
        );
        assert_eq!(
            reply.unwrap().map(|choice| choice.word),
            Some("rebut".to_string())
        );
        let third = solver.cached_predictive_choice(
            request_date,
            &[
                ("cigar".to_string(), opener_pattern),
                ("rebut".to_string(), reply_pattern),
            ],
            false,
            &|| false,
        );
        assert_eq!(
            third.unwrap().map(|choice| choice.word),
            Some("sissy".to_string())
        );
    }

    #[test]
    fn cached_predictive_choice_uses_recent_opener_artifact_when_exact_date_is_missing() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let artifact_date = NaiveDate::from_ymd_opt(2026, 3, 9).expect("valid");
        let request_date = NaiveDate::from_ymd_opt(2026, 3, 16).expect("valid");
        let artifact = PredictiveOpenerArtifact {
            identity: solver.predictive_book_identity(artifact_date),
            opener: "cigar".to_string(),
            search_window_start: NaiveDate::from_ymd_opt(2026, 2, 8).expect("valid"),
            search_window_end: artifact_date,
            games: 30,
            four_guess_games: 10,
            average_guesses: 3.3,
            failures: 0,
            holdout_window_start: None,
            holdout_window_end: None,
            holdout_games: 0,
            holdout_four_guess_games: 0,
            holdout_average_guesses: 0.0,
            holdout_failures: 0,
            proxy_cost: None,
            lookahead_cost: None,
            exact_cost: None,
        };
        write_predictive_artifact(&solver.opener_artifact_path(artifact_date), &artifact)
            .expect("write opener artifact");

        let choice = solver.cached_predictive_choice(request_date, &[], false, &|| false);
        assert_eq!(
            choice.unwrap().map(|choice| choice.word),
            Some("cigar".to_string())
        );
    }

    #[test]
    fn cached_predictive_choice_prefers_exact_date_opener_artifact_over_recent_one() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let older_date = NaiveDate::from_ymd_opt(2026, 3, 9).expect("valid");
        let exact_date = NaiveDate::from_ymd_opt(2026, 3, 16).expect("valid");
        let older = PredictiveOpenerArtifact {
            identity: solver.predictive_book_identity(older_date),
            opener: "cigar".to_string(),
            search_window_start: NaiveDate::from_ymd_opt(2026, 2, 8).expect("valid"),
            search_window_end: older_date,
            games: 30,
            four_guess_games: 10,
            average_guesses: 3.3,
            failures: 0,
            holdout_window_start: None,
            holdout_window_end: None,
            holdout_games: 0,
            holdout_four_guess_games: 0,
            holdout_average_guesses: 0.0,
            holdout_failures: 0,
            proxy_cost: None,
            lookahead_cost: None,
            exact_cost: None,
        };
        let exact = PredictiveOpenerArtifact {
            identity: solver.predictive_book_identity(exact_date),
            opener: "rebut".to_string(),
            search_window_start: NaiveDate::from_ymd_opt(2026, 2, 15).expect("valid"),
            search_window_end: exact_date,
            games: 30,
            four_guess_games: 8,
            average_guesses: 3.2,
            failures: 0,
            holdout_window_start: None,
            holdout_window_end: None,
            holdout_games: 0,
            holdout_four_guess_games: 0,
            holdout_average_guesses: 0.0,
            holdout_failures: 0,
            proxy_cost: None,
            lookahead_cost: None,
            exact_cost: None,
        };
        write_predictive_artifact(&solver.opener_artifact_path(older_date), &older)
            .expect("write older opener artifact");
        write_predictive_artifact(&solver.opener_artifact_path(exact_date), &exact)
            .expect("write exact opener artifact");

        let choice = solver.cached_predictive_choice(exact_date, &[], false, &|| false);
        assert_eq!(
            choice.unwrap().map(|choice| choice.word),
            Some("rebut".to_string())
        );
    }

    #[test]
    fn live_backtest_works_without_disk_books() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let date = NaiveDate::from_ymd_opt(2026, 3, 9).expect("valid");
        solver.data_mut().history_dates = vec![NytDailyEntry {
            id: Some(1),
            solution: "cigar".to_string(),
            print_date: date,
            days_since_launch: Some(1),
            editor: None,
        }];

        let report = solver
            .backtest_detailed_with_book_usage(date, date, 3, PredictiveBookUsage::None)
            .expect("live backtest");
        assert_eq!(report.summary.games, 1);
        assert_eq!(report.summary.coverage_gaps, 0);
    }

    #[test]
    fn exact_mode_uses_exhaustive_search_for_tiny_states() {
        let config = PriorConfig::default();
        assert_eq!(
            exact_suggestion_mode(&config, config.exact_exhaustive_threshold),
            Some(ExactSuggestionMode::Exhaustive)
        );
    }

    #[test]
    fn exact_mode_keeps_pooled_search_between_thresholds() {
        let config = PriorConfig {
            exact_threshold: 16,
            exact_exhaustive_threshold: 8,
            ..PriorConfig::default()
        };
        assert_eq!(
            exact_suggestion_mode(&config, 12),
            Some(ExactSuggestionMode::Pooled)
        );
        assert_eq!(exact_suggestion_mode(&config, 17), None);
    }

    #[test]
    fn exact_subset_key_inlines_small_subsets() {
        let key = ExactSubsetKey::from_sorted_subset(&[1, 4, 9, 15]);
        assert!(matches!(
            key,
            ExactSubsetKey(ExactSubsetStorage::Inline { len: 4, .. })
        ));
    }

    #[test]
    fn exact_subset_key_boxes_large_subsets() {
        let subset = (0..17).collect::<Vec<_>>();
        let key = ExactSubsetKey::from_sorted_subset(&subset);
        assert!(matches!(key, ExactSubsetKey(ExactSubsetStorage::Heap(_))));
    }

    #[test]
    fn proxy_ordering_beats_raw_entropy() {
        let guesses = vec!["alpha".to_string(), "bravo".to_string()];
        let better_proxy = GuessMetrics {
            guess_index: 0,
            entropy: 3.0,
            solve_probability: 0.1,
            expected_remaining: 2.0,
            force_in_two: false,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 2,
            largest_non_green_bucket_mass: 0.25,
            high_mass_ambiguous_bucket_count: 1,
            smoothness_penalty: 0.10,
            large_non_green_bucket_count: 1,
            dangerous_mass_bucket_count: 1,
            non_green_mass_in_large_buckets: 0.25,
            proxy_cost: 1.8,
            large_state_score: 1.0,
            posterior_answer_probability: 0.0,
        };
        let worse_proxy = GuessMetrics {
            guess_index: 1,
            entropy: 4.0,
            solve_probability: 0.1,
            expected_remaining: 2.0,
            force_in_two: false,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 3,
            largest_non_green_bucket_mass: 0.35,
            high_mass_ambiguous_bucket_count: 2,
            smoothness_penalty: 0.35,
            large_non_green_bucket_count: 2,
            dangerous_mass_bucket_count: 2,
            non_green_mass_in_large_buckets: 0.35,
            proxy_cost: 2.2,
            large_state_score: 0.2,
            posterior_answer_probability: 0.0,
        };
        assert_eq!(
            compare_guess_metrics(&better_proxy, &worse_proxy, &guesses),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn force_in_two_wins_proxy_ties_only() {
        let force = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "alpha".into(),
            entropy: 3.0,
            solve_probability: 0.1,
            expected_remaining: 2.0,
            force_in_two: true,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 1,
            largest_non_green_bucket_mass: 0.20,
            large_non_green_bucket_count: 0,
            dangerous_mass_bucket_count: 0,
            non_green_mass_in_large_buckets: 0.0,
            proxy_cost: Some(2.0),
            large_state_score: Some(1.0),
            posterior_answer_probability: 0.0,
            lookahead_cost: None,
            exact_cost: None,
        };
        let non_force = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "bravo".into(),
            entropy: 3.0,
            solve_probability: 0.1,
            expected_remaining: 2.0,
            force_in_two: false,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 1,
            largest_non_green_bucket_mass: 0.20,
            large_non_green_bucket_count: 0,
            dangerous_mass_bucket_count: 0,
            non_green_mass_in_large_buckets: 0.0,
            proxy_cost: Some(2.0),
            large_state_score: Some(0.8),
            posterior_answer_probability: 0.0,
            lookahead_cost: None,
            exact_cost: None,
        };
        assert_eq!(
            compare_suggestions(&force, &non_force),
            std::cmp::Ordering::Less
        );

        let clearly_better = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            proxy_cost: Some(1.9),
            ..non_force.clone()
        };
        assert_eq!(
            compare_suggestions(&clearly_better, &force),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn force_in_two_breaks_exact_cost_ties_only() {
        let force = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "alpha".into(),
            entropy: 3.0,
            solve_probability: 0.1,
            expected_remaining: 2.0,
            force_in_two: true,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 1,
            largest_non_green_bucket_mass: 0.20,
            large_non_green_bucket_count: 0,
            dangerous_mass_bucket_count: 0,
            non_green_mass_in_large_buckets: 0.0,
            proxy_cost: Some(2.0),
            large_state_score: Some(1.0),
            posterior_answer_probability: 0.0,
            lookahead_cost: Some(2.0),
            exact_cost: Some(3.0),
        };
        let non_force = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "bravo".into(),
            force_in_two: false,
            ..force.clone()
        };
        assert_eq!(
            compare_exact_costs(
                &force,
                &non_force,
                force.exact_cost,
                non_force.exact_cost,
                false
            ),
            std::cmp::Ordering::Less
        );

        let better_exact = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            exact_cost: Some(2.5),
            ..non_force.clone()
        };
        assert_eq!(
            compare_exact_costs(
                &better_exact,
                &force,
                better_exact.exact_cost,
                force.exact_cost,
                false,
            ),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn force_in_two_does_not_beat_better_lookahead_score() {
        let force = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "alpha".into(),
            entropy: 3.0,
            solve_probability: 0.1,
            expected_remaining: 2.0,
            force_in_two: true,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 1,
            largest_non_green_bucket_mass: 0.20,
            large_non_green_bucket_count: 0,
            dangerous_mass_bucket_count: 0,
            non_green_mass_in_large_buckets: 0.0,
            proxy_cost: Some(2.0),
            large_state_score: Some(1.0),
            posterior_answer_probability: 0.0,
            lookahead_cost: Some(3.0),
            exact_cost: None,
        };
        let better = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "bravo".into(),
            force_in_two: false,
            lookahead_cost: Some(2.5),
            ..force.clone()
        };
        assert_eq!(
            compare_lookahead(&better, &force, false),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn final_turn_prefers_immediate_solve_probability_over_future_information() {
        let informative = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "alpha".into(),
            entropy: 4.0,
            solve_probability: 0.0,
            expected_remaining: 1.1,
            force_in_two: true,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 1,
            largest_non_green_bucket_mass: 0.1,
            large_non_green_bucket_count: 0,
            dangerous_mass_bucket_count: 0,
            non_green_mass_in_large_buckets: 0.0,
            proxy_cost: Some(1.0),
            large_state_score: Some(4.0),
            posterior_answer_probability: 0.0,
            lookahead_cost: Some(1.0),
            exact_cost: Some(1.0),
        };
        let likely_answer = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "bravo".into(),
            entropy: 0.1,
            solve_probability: 0.6,
            posterior_answer_probability: 0.6,
            force_in_two: false,
            proxy_cost: Some(9.0),
            large_state_score: Some(-9.0),
            lookahead_cost: Some(9.0),
            exact_cost: Some(9.0),
            ..informative.clone()
        };

        assert_eq!(
            compare_final_turn(&likely_answer, &informative),
            std::cmp::Ordering::Less
        );
        assert!(!should_use_final_turn_objective(4));
        assert!(should_use_final_turn_objective(5));
        assert!(should_use_final_turn_objective(6));
    }

    #[test]
    fn two_turn_ranking_prefers_a_guaranteed_probe_over_unbounded_exact_cost() {
        let solver = test_solver_with_answer_count(
            &[
                "cajon", "capon", "canon", "fanon", "junco", "olate", "vroom", "axion", "bagsy",
            ],
            4,
        );
        let weights = vec![0.18, 0.18, 0.46, 0.18];
        let state = super::SolveState {
            condition_only: false,
            surviving: vec![0, 1, 2, 3],
            fallback_surviving: Vec::new(),
            fallback_active: false,
            modeled_weights: weights.clone(),
            recovery_weights: weights.clone(),
            weights,
            modeled_total_weight: 1.0,
            total_weight: 1.0,
            recovery_mode_used: None,
        };
        let observations = vec![
            (
                "olate".to_string(),
                crate::scoring::parse_feedback("10100").unwrap(),
            ),
            (
                "vroom".to_string(),
                crate::scoring::parse_feedback("00020").unwrap(),
            ),
            (
                "axion".to_string(),
                crate::scoring::parse_feedback("10022").unwrap(),
            ),
            (
                "bagsy".to_string(),
                crate::scoring::parse_feedback("02000").unwrap(),
            ),
        ];
        let batch = solver
            .suggestion_batch_internal_with_search_mode_controlled(
                &state,
                solver.guesses.len(),
                Some(super::PredictiveContext {
                    hard_mode: false,
                    as_of: chrono::NaiveDate::from_ymd_opt(2026, 8, 26).unwrap(),
                    observations: &observations,
                }),
                PredictiveBookUsage::None,
                Some(PredictiveSearchMode::Exact(ExactSuggestionMode::Exhaustive)),
                &|| false,
            )
            .unwrap();
        assert_eq!(batch.suggestions[0].word, "junco");
        assert!(batch.suggestions[0].force_in_two);
    }

    #[test]
    fn two_turn_success_metric_matches_feedback_bucket_oracle() {
        let mut solver =
            test_solver_with_answer_count(&["cajon", "capon", "canon", "fanon", "junco"], 4);
        solver.data_mut().answers.push(AnswerRecord {
            word: "zzzzz".to_string(),
            in_seed: false,
            manual_entry: true,
            manual_weight: 1.0,
            history_dates: Vec::new(),
        });
        let weights = vec![0.16, 0.16, 0.32, 0.16, 0.20];
        let state = super::SolveState {
            condition_only: false,
            surviving: vec![0, 1, 2, 3, 4],
            fallback_surviving: Vec::new(),
            fallback_active: false,
            modeled_weights: weights.clone(),
            recovery_weights: weights.clone(),
            weights: weights.clone(),
            modeled_total_weight: 1.0,
            total_weight: 1.0,
            recovery_mode_used: None,
        };
        let scores = solver
            .two_turn_success_by_guess_controlled(&state, &|| false)
            .unwrap();
        assert!(!solver.guess_index.contains_key("zzzzz"));

        for (guess_index, guess) in solver.guesses.iter().enumerate() {
            let mut best_by_feedback = std::collections::HashMap::<u8, f64>::new();
            for (answer_index, weight) in weights.iter().enumerate() {
                if !solver
                    .guess_index
                    .contains_key(&solver.answers[answer_index].word)
                {
                    continue;
                }
                let feedback = score_guess(guess, &solver.answers[answer_index].word);
                best_by_feedback
                    .entry(feedback)
                    .and_modify(|best| *best = best.max(*weight))
                    .or_insert(*weight);
            }
            let expected = best_by_feedback.values().sum::<f64>();
            assert!(
                (scores[guess_index] - expected).abs() < 1e-12,
                "{guess}: computed {} versus oracle {expected}",
                scores[guess_index]
            );
        }
        assert!((scores[solver.guess_index["junco"]] - 0.8).abs() < 1e-12);

        let observations = vec![("olate".to_string(), 0); 4];
        let result = solver.suggestion_batch_internal_with_search_mode_controlled(
            &state,
            solver.guesses.len(),
            Some(super::PredictiveContext {
                hard_mode: false,
                as_of: chrono::NaiveDate::from_ymd_opt(2026, 8, 26).unwrap(),
                observations: &observations,
            }),
            PredictiveBookUsage::None,
            Some(PredictiveSearchMode::ProxyOnly),
            &|| false,
        );
        assert!(result.unwrap_err().to_string().contains("guess"));
        let finite = solver
            .finite_suggestion_batch(
                &state,
                solver.guesses.len(),
                Some(super::PredictiveContext {
                    hard_mode: false,
                    as_of: chrono::NaiveDate::from_ymd_opt(2026, 8, 26).unwrap(),
                    observations: &observations,
                }),
                super::FiniteSearchOptions::fast_fixed_work(),
                &|| false,
            )
            .unwrap();
        assert!(!finite.suggestions.is_empty());
        assert!(
            finite
                .suggestions
                .iter()
                .all(|suggestion| !suggestion.force_in_two)
        );
    }

    #[test]
    fn surviving_answers_are_legal_final_hard_mode_replies() {
        let solver = test_solver_with_answer_count(
            &[
                "dread", "added", "tread", "cajon", "capon", "canon", "fanon", "junco", "olate",
                "caper",
            ],
            8,
        );
        let observations = vec![("olate".to_string(), score_guess("olate", "dread"))];
        let surviving = (0..solver.answers.len())
            .filter(|answer_index| {
                score_guess("olate", &solver.answers[*answer_index].word) == observations[0].1
            })
            .collect::<Vec<_>>();
        assert!(surviving.len() >= 2, "exercise a nontrivial final choice");
        assert!(surviving.contains(&solver.guess_index["dread"]));
        assert!(surviving.contains(&solver.guess_index["added"]));
        assert!(hard_mode_violation(&observations, "caper").is_none());
        let weights = (0..solver.answers.len())
            .map(|answer_index| {
                if surviving.contains(&answer_index) {
                    (answer_index + 1) as f64
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let total_weight = surviving.iter().map(|index| weights[*index]).sum::<f64>();
        let state = super::SolveState {
            condition_only: false,
            surviving: surviving.clone(),
            fallback_surviving: Vec::new(),
            fallback_active: false,
            modeled_weights: weights.clone(),
            recovery_weights: weights.clone(),
            weights: weights.clone(),
            modeled_total_weight: total_weight,
            total_weight,
            recovery_mode_used: None,
        };
        let scores = solver
            .two_turn_success_by_guess_controlled(&state, &|| false)
            .unwrap();

        for (guess_index, guess) in solver.guesses.iter().enumerate() {
            if hard_mode_violation(&observations, guess).is_some() {
                continue;
            }
            let mut best_by_feedback = std::collections::HashMap::<u8, f64>::new();
            for answer_index in &surviving {
                let answer = &solver.answers[*answer_index].word;
                let pattern = score_guess(guess, answer);
                let mut child_observations = observations.clone();
                child_observations.push((guess.clone(), pattern));
                assert!(
                    hard_mode_violation(&child_observations, answer).is_none(),
                    "{answer} must remain a legal final reply after {guess}"
                );
                best_by_feedback
                    .entry(pattern)
                    .and_modify(|best| *best = best.max(weights[*answer_index]))
                    .or_insert(weights[*answer_index]);
            }
            let expected = best_by_feedback.values().sum::<f64>() / total_weight;
            assert!(
                (scores[guess_index] - expected).abs() < 1e-12,
                "{guess}: computed {} versus hard-mode oracle {expected}",
                scores[guess_index]
            );
        }
    }

    #[test]
    fn large_state_split_ordering_deemphasizes_solve_probability() {
        let guesses = vec!["alpha".to_string(), "bravo".to_string()];
        let safer_split = GuessMetrics {
            guess_index: 0,
            entropy: 4.8,
            solve_probability: 0.0,
            expected_remaining: 3.0,
            force_in_two: false,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 4,
            largest_non_green_bucket_mass: 0.18,
            high_mass_ambiguous_bucket_count: 1,
            smoothness_penalty: 0.08,
            large_non_green_bucket_count: 1,
            dangerous_mass_bucket_count: 1,
            non_green_mass_in_large_buckets: 0.18,
            proxy_cost: 1.8,
            large_state_score: 1.2,
            posterior_answer_probability: 0.0,
        };
        let gambler = GuessMetrics {
            guess_index: 1,
            entropy: 4.2,
            solve_probability: 0.3,
            expected_remaining: 3.0,
            force_in_two: false,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 6,
            largest_non_green_bucket_mass: 0.32,
            high_mass_ambiguous_bucket_count: 2,
            smoothness_penalty: 0.28,
            large_non_green_bucket_count: 2,
            dangerous_mass_bucket_count: 2,
            non_green_mass_in_large_buckets: 0.32,
            proxy_cost: 1.8,
            large_state_score: 0.5,
            posterior_answer_probability: 0.4,
        };
        assert_eq!(
            compare_guess_metrics_for_state(&safer_split, &gambler, &guesses, true),
            std::cmp::Ordering::Less
        );
        let safer_suggestion = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "alpha".into(),
            entropy: safer_split.entropy,
            solve_probability: safer_split.solve_probability,
            expected_remaining: safer_split.expected_remaining,
            force_in_two: safer_split.force_in_two,
            known_absent_letter_hits: safer_split.known_absent_letter_hits,
            worst_non_green_bucket_size: safer_split.worst_non_green_bucket_size,
            largest_non_green_bucket_mass: safer_split.largest_non_green_bucket_mass,
            large_non_green_bucket_count: safer_split.large_non_green_bucket_count,
            dangerous_mass_bucket_count: safer_split.dangerous_mass_bucket_count,
            non_green_mass_in_large_buckets: safer_split.non_green_mass_in_large_buckets,
            proxy_cost: Some(safer_split.proxy_cost),
            large_state_score: Some(safer_split.large_state_score),
            posterior_answer_probability: safer_split.posterior_answer_probability,
            lookahead_cost: None,
            exact_cost: None,
        };
        let gambler_suggestion = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "bravo".into(),
            entropy: gambler.entropy,
            solve_probability: gambler.solve_probability,
            expected_remaining: gambler.expected_remaining,
            force_in_two: gambler.force_in_two,
            known_absent_letter_hits: gambler.known_absent_letter_hits,
            worst_non_green_bucket_size: gambler.worst_non_green_bucket_size,
            largest_non_green_bucket_mass: gambler.largest_non_green_bucket_mass,
            large_non_green_bucket_count: gambler.large_non_green_bucket_count,
            dangerous_mass_bucket_count: gambler.dangerous_mass_bucket_count,
            non_green_mass_in_large_buckets: gambler.non_green_mass_in_large_buckets,
            proxy_cost: Some(gambler.proxy_cost),
            large_state_score: Some(gambler.large_state_score),
            posterior_answer_probability: gambler.posterior_answer_probability,
            lookahead_cost: None,
            exact_cost: None,
        };
        assert_eq!(
            compare_suggestions_for_state(&safer_suggestion, &gambler_suggestion, true),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn large_state_split_ordering_prefers_fewer_known_absent_letters_on_entropy_ties() {
        let guesses = vec!["alpha".to_string(), "bravo".to_string()];
        let cleaner = GuessMetrics {
            guess_index: 0,
            entropy: 4.5,
            solve_probability: 0.0,
            expected_remaining: 3.0,
            force_in_two: false,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 4,
            largest_non_green_bucket_mass: 0.20,
            high_mass_ambiguous_bucket_count: 1,
            smoothness_penalty: 0.10,
            large_non_green_bucket_count: 1,
            dangerous_mass_bucket_count: 1,
            non_green_mass_in_large_buckets: 0.20,
            proxy_cost: 1.8,
            large_state_score: 1.0,
            posterior_answer_probability: 0.0,
        };
        let grayer = GuessMetrics {
            guess_index: 1,
            known_absent_letter_hits: 2,
            ..cleaner
        };
        assert_eq!(
            compare_guess_metrics_for_state(&cleaner, &grayer, &guesses, true),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn medium_second_guess_coverage_overrides_weaker_proxy() {
        let guesses = vec!["alpha".to_string(), "bravo".to_string()];
        let baseline = GuessMetrics {
            guess_index: 0,
            entropy: 3.5,
            solve_probability: 0.1,
            expected_remaining: 2.5,
            force_in_two: false,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 3,
            largest_non_green_bucket_mass: 0.24,
            high_mass_ambiguous_bucket_count: 1,
            smoothness_penalty: 0.12,
            large_non_green_bucket_count: 1,
            dangerous_mass_bucket_count: 1,
            non_green_mass_in_large_buckets: 0.24,
            proxy_cost: 1.8,
            large_state_score: 0.9,
            posterior_answer_probability: 0.0,
        };
        let stronger_proxy = GuessMetrics {
            guess_index: 1,
            proxy_cost: 1.6,
            ..baseline
        };
        let mut coverage = super::FxHashMap::default();
        coverage.insert(
            0,
            super::ThreeSolveCoverage {
                mass: 0.90,
                uncovered_answers: 1,
                uncovered_buckets: 1,
            },
        );
        coverage.insert(
            1,
            super::ThreeSolveCoverage {
                mass: 0.40,
                uncovered_answers: 4,
                uncovered_buckets: 2,
            },
        );
        assert_eq!(
            super::compare_guess_metrics_with_coverage(
                &baseline,
                &stronger_proxy,
                &guesses,
                false,
                &coverage
            ),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn medium_second_guess_suggestion_coverage_overrides_proxy_tie_break() {
        let mut coverage = super::FxHashMap::default();
        coverage.insert(
            0,
            super::ThreeSolveCoverage {
                mass: 0.85,
                uncovered_answers: 1,
                uncovered_buckets: 1,
            },
        );
        coverage.insert(
            1,
            super::ThreeSolveCoverage {
                mass: 0.20,
                uncovered_answers: 5,
                uncovered_buckets: 3,
            },
        );
        let guess_index =
            HashMap::from([("alpha".to_string(), 0usize), ("bravo".to_string(), 1usize)]);
        let better_coverage = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "alpha".into(),
            entropy: 3.0,
            solve_probability: 0.1,
            expected_remaining: 2.0,
            force_in_two: false,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 2,
            largest_non_green_bucket_mass: 0.20,
            large_non_green_bucket_count: 1,
            dangerous_mass_bucket_count: 1,
            non_green_mass_in_large_buckets: 0.20,
            proxy_cost: Some(2.2),
            large_state_score: Some(0.8),
            posterior_answer_probability: 0.0,
            lookahead_cost: Some(3.0),
            exact_cost: None,
        };
        let stronger_proxy = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "bravo".into(),
            proxy_cost: Some(1.8),
            lookahead_cost: Some(2.8),
            ..better_coverage.clone()
        };
        assert_eq!(
            super::compare_suggestions_with_coverage(
                &better_coverage,
                &stronger_proxy,
                false,
                &guess_index,
                &coverage,
            ),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn pooled_exact_candidates_keep_surviving_answers() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake", "blush"]);
        let state = super::SolveState {
            condition_only: false,
            surviving: vec![0, 1],
            fallback_surviving: Vec::new(),
            fallback_active: false,
            modeled_weights: vec![1.0; solver.answers.len()],
            recovery_weights: vec![1.0; solver.answers.len()],
            weights: vec![1.0; solver.answers.len()],
            modeled_total_weight: 2.0,
            total_weight: 2.0,
            recovery_mode_used: None,
        };
        let suggestions = vec![
            super::Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "humph".into(),
                entropy: 5.0,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 2,
                largest_non_green_bucket_mass: 0.40,
                large_non_green_bucket_count: 1,
                dangerous_mass_bucket_count: 1,
                non_green_mass_in_large_buckets: 0.40,
                proxy_cost: Some(1.5),
                large_state_score: Some(0.6),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
            super::Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "awake".into(),
                entropy: 4.0,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 2,
                largest_non_green_bucket_mass: 0.35,
                large_non_green_bucket_count: 1,
                dangerous_mass_bucket_count: 1,
                non_green_mass_in_large_buckets: 0.35,
                proxy_cost: Some(1.6),
                large_state_score: Some(0.7),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
        ];

        let candidates = solver
            .collect_exact_candidates(&state, &suggestions, solver.config.exact_candidate_pool)
            .expect("candidates");
        assert!(candidates.contains(&0));
        assert!(candidates.contains(&1));
    }

    #[test]
    fn registered_pool_scalars_control_expansion_and_source_quotas() {
        assert_eq!(super::scaled_pool_size(10, 2.5), 25);
        assert_eq!(super::scaled_pool_size(10, 1.5), 15);
        assert_eq!(super::fractional_pool_take(96, 0.5), 48);
        assert_eq!(super::fractional_pool_take(96, 0.25), 24);
        assert_eq!(super::fractional_pool_take(96, 1.0 / 6.0), 16);
        assert_eq!(super::fractional_pool_take(96, 0.125), 12);
    }

    #[test]
    fn pooled_exact_candidates_include_force_and_worst_bucket_guesses() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake", "blush"]);
        let state = super::SolveState {
            condition_only: false,
            surviving: vec![0, 1],
            fallback_surviving: Vec::new(),
            fallback_active: false,
            modeled_weights: vec![1.0; solver.answers.len()],
            recovery_weights: vec![1.0; solver.answers.len()],
            weights: vec![1.0; solver.answers.len()],
            modeled_total_weight: 2.0,
            total_weight: 2.0,
            recovery_mode_used: None,
        };
        let suggestions = vec![
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "humph".into(),
                entropy: 5.0,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 4,
                largest_non_green_bucket_mass: 0.45,
                large_non_green_bucket_count: 2,
                dangerous_mass_bucket_count: 2,
                non_green_mass_in_large_buckets: 0.45,
                proxy_cost: Some(1.5),
                large_state_score: Some(0.5),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "awake".into(),
                entropy: 4.0,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: true,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 3,
                largest_non_green_bucket_mass: 0.25,
                large_non_green_bucket_count: 1,
                dangerous_mass_bucket_count: 1,
                non_green_mass_in_large_buckets: 0.25,
                proxy_cost: Some(1.6),
                large_state_score: Some(0.8),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "blush".into(),
                entropy: 3.0,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 1,
                largest_non_green_bucket_mass: 0.05,
                large_non_green_bucket_count: 0,
                dangerous_mass_bucket_count: 0,
                non_green_mass_in_large_buckets: 0.0,
                proxy_cost: Some(1.7),
                large_state_score: Some(0.9),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
        ];

        let candidates = solver
            .collect_exact_candidates(&state, &suggestions, solver.config.exact_candidate_pool)
            .expect("candidates");
        assert!(candidates.contains(solver.guess_index.get("awake").expect("awake")));
        assert!(candidates.contains(solver.guess_index.get("blush").expect("blush")));
    }

    #[test]
    fn top_guess_indexes_for_subset_appends_surviving_answers_after_cutoff() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let subset = vec![0, 1];
        let weights = vec![1.0; solver.answers.len()];

        let full = solver.top_guess_indexes_for_subset(&subset, &weights, solver.guesses.len());
        let shortlisted = solver.top_guess_indexes_for_subset(&subset, &weights, 1);

        assert_eq!(shortlisted.first(), full.first());
        assert!(shortlisted.contains(solver.guess_index.get("cigar").expect("cigar")));
        assert!(shortlisted.contains(solver.guess_index.get("rebut").expect("rebut")));
    }

    #[test]
    fn lookahead_uses_exact_recursion_for_small_children() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        solver.config.exact_threshold = 2;
        solver.config.lookahead_threshold = 4;
        let subset = vec![0, 1];
        let weights = vec![1.0; solver.answers.len()];
        let mut exact_memo = PredictiveMemoMap::default();
        let mut exact_scratch = ExactSearchScratch::new();
        let mut lookahead_memo = PredictiveMemoMap::default();

        let lookahead_value = solver
            .lookahead_child_value(
                &subset,
                &weights,
                false,
                &mut exact_memo,
                &mut exact_scratch,
                &mut lookahead_memo,
            )
            .expect("lookahead value");
        let exact_value = solver
            .exact_best_cost(
                &subset,
                &weights,
                &mut PredictiveMemoMap::default(),
                &mut ExactSearchScratch::new(),
                0,
            )
            .expect("exact value");
        assert!((lookahead_value - exact_value).abs() < 1e-9);
    }

    #[test]
    fn weighted_exact_pruning_matches_exhaustive_root_cost_for_skewed_mass() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy"]);
        solver.config.exact_threshold = 3;
        solver.config.exact_exhaustive_threshold = 3;
        let subset = vec![0, 1, 2];
        let weights = vec![0.40, 0.59, 0.01];

        let mut root_costs = Vec::new();
        for guess_index in 0..solver.guesses.len() {
            root_costs.push(
                solver
                    .exact_cost_for_guess(
                        guess_index,
                        super::ExactCostContext {
                            subset: &subset,
                            weights: &weights,
                            memo: &mut PredictiveMemoMap::default(),
                            best_bound: f64::INFINITY,
                            scratch: &mut ExactSearchScratch::new(),
                            depth: 0,
                        },
                    )
                    .expect("root cost"),
            );
        }
        let exhaustive = root_costs.iter().copied().fold(f64::INFINITY, f64::min);
        let old_uniform_count_bound =
            crate::small_state::SmallStateTable::build(subset.len()).lower_bound(subset.len());
        assert!(root_costs[0] <= old_uniform_count_bound);
        assert!(root_costs[0] > exhaustive);

        let admissible = super::weighted_exact_lower_bound(&subset, &weights).expect("bound");
        assert!(admissible <= exhaustive + 1e-12);
        let exact = solver
            .exact_best_cost(
                &subset,
                &weights,
                &mut PredictiveMemoMap::default(),
                &mut ExactSearchScratch::new(),
                0,
            )
            .expect("exact value");
        assert!((exact - exhaustive).abs() <= 1e-12);
    }

    #[test]
    fn exact_root_bucket_bound_is_admissible_with_skewed_and_zero_mass() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph", "eerie", "alley"]);
        solver.config.exact_threshold = solver.answers.len();
        solver.config.exact_exhaustive_threshold = solver.answers.len();
        let subset = (0..solver.answers.len()).collect::<Vec<_>>();
        for weights in [vec![1.0; 6], vec![0.5, 0.2, 0.1, 0.0, 0.05, 0.15]] {
            for guess_index in 0..solver.guesses.len() {
                let lower = solver
                    .exact_root_cost_lower_bound(guess_index, &subset, &weights)
                    .expect("root lower bound");
                let exact = solver
                    .exact_cost_for_guess(
                        guess_index,
                        super::ExactCostContext {
                            subset: &subset,
                            weights: &weights,
                            memo: &mut PredictiveMemoMap::default(),
                            best_bound: f64::INFINITY,
                            scratch: &mut ExactSearchScratch::new(),
                            depth: 0,
                        },
                    )
                    .expect("root exact cost");
                assert!(
                    lower <= exact + 1e-10,
                    "{}: lower={lower} exact={exact}",
                    solver.guesses[guess_index]
                );
            }
        }
    }

    #[test]
    fn exact_root_bucket_bound_stays_finite_at_large_valid_mass() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph", "eerie", "alley"]);
        let weights = vec![f64::MAX * 0.75, 1.0, 0.0, 0.0, 0.0, 0.0];
        let guess_index = solver.guess_index["alley"];
        let lower = solver
            .exact_root_cost_lower_bound(guess_index, &[0, 1], &weights)
            .expect("valid-mass lower bound");
        assert!(lower.is_finite());
        assert!((1.0..=3.0).contains(&lower));
    }

    #[test]
    fn pooled_exact_root_bound_preserves_requested_ranked_prefix() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake", "blush"]);
        solver.config.exact_threshold = 6;
        solver.config.exact_exhaustive_threshold = 2;
        let date = NaiveDate::from_ymd_opt(2026, 3, 9).expect("date");
        for weights in [[1.0; 6], [10.0, 1.0, 2.0, 0.5, 1.0, 3.0]] {
            let mut state = solver.initial_state(date);
            state.weights.copy_from_slice(&weights);
            state.total_weight = weights.iter().sum();
            let all = solver
                .suggestions(&state, solver.guesses.len())
                .expect("full exact list");
            for top in [1, 2, 3] {
                let bounded = solver.suggestions(&state, top).expect("bounded exact list");
                for (actual, expected) in bounded.iter().zip(all.iter()) {
                    assert_eq!(actual.word, expected.word);
                    assert_eq!(actual.exact_cost, expected.exact_cost);
                }
            }
        }
    }

    #[test]
    fn exhaustive_and_escalated_exact_bounds_preserve_ranked_prefix() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake", "blush"]);
        let date = NaiveDate::from_ymd_opt(2026, 3, 9).expect("date");
        for (mode, exact_threshold, exhaustive_threshold) in [
            (
                PredictiveSearchMode::Exact(ExactSuggestionMode::Exhaustive),
                6,
                6,
            ),
            (PredictiveSearchMode::EscalatedExact, 2, 2),
        ] {
            solver.config.exact_threshold = exact_threshold;
            solver.config.exact_exhaustive_threshold = exhaustive_threshold;
            for weights in [[1.0; 6], [10.0, 1.0, 2.0, 0.0, 1.0, 3.0]] {
                let mut state = solver.initial_state(date);
                state.weights.copy_from_slice(&weights);
                state.total_weight = weights.iter().sum();
                let all = solver
                    .suggestion_batch_internal_with_search_mode_controlled(
                        &state,
                        solver.guesses.len(),
                        None,
                        PredictiveBookUsage::None,
                        Some(mode),
                        &|| false,
                    )
                    .expect("full list");
                for top in [1, 2, 3] {
                    let bounded = solver
                        .suggestion_batch_internal_with_search_mode_controlled(
                            &state,
                            top,
                            None,
                            PredictiveBookUsage::None,
                            Some(mode),
                            &|| false,
                        )
                        .expect("bounded list");
                    assert_eq!(bounded.suggestions.len(), top);
                    assert_eq!(
                        bounded.execution.root_selection_optimal,
                        all.execution.root_selection_optimal
                    );
                    for (actual, expected) in bounded.suggestions.iter().zip(all.suggestions.iter())
                    {
                        assert_eq!(actual.word, expected.word);
                        assert_eq!(actual.exact_cost, expected.exact_cost);
                    }
                }
            }
        }
    }

    #[test]
    fn weighted_search_mass_validation_covers_numeric_boundaries() {
        assert_eq!(
            super::weighted_exact_lower_bound(&[], &[]).expect("empty bound"),
            0.0
        );
        assert_eq!(
            super::weighted_exact_lower_bound(&[0, 1], &[2.0, 0.0]).expect("one positive mass"),
            1.0
        );
        for (weights, expected_message) in [
            (vec![0.0, 0.0], "zero-mass"),
            (vec![1.0, -0.1], "finite and non-negative"),
            (vec![1.0, f64::NAN], "finite and non-negative"),
            (vec![1.0, f64::INFINITY], "finite and non-negative"),
        ] {
            let error = super::weighted_exact_lower_bound(&[0, 1], &weights)
                .expect_err("invalid mass must fail");
            assert!(
                error.to_string().contains(expected_message),
                "weights={weights:?} error={error}"
            );
        }
        let error = super::weighted_exact_lower_bound(&[0, 2], &[1.0, 1.0])
            .expect_err("out-of-range answer index must fail");
        assert!(error.to_string().contains("out of range"));
    }

    #[test]
    fn exact_pruning_matches_independent_slow_reference_on_tractable_states() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake", "blush"]);
        solver.config.exact_threshold = solver.answers.len();
        solver.config.exact_exhaustive_threshold = solver.answers.len();

        for seed in 0..13usize {
            let weights = (0..solver.answers.len())
                .map(|index| {
                    if (index + seed) % 5 == 0 {
                        0.0
                    } else {
                        (((index + 1) * (seed + 3)) % 17 + 1) as f64
                    }
                })
                .collect::<Vec<_>>();
            for mask in 1usize..(1usize << solver.answers.len()) {
                let subset = (0..solver.answers.len())
                    .filter(|index| mask & (1usize << index) != 0)
                    .collect::<Vec<_>>();
                if !(2..=5).contains(&subset.len())
                    || subset.iter().all(|index| weights[*index] == 0.0)
                {
                    continue;
                }
                let expected =
                    slow_exact_best_cost(&solver, &subset, &weights, &mut HashMap::new());
                let lower_bound =
                    super::weighted_exact_lower_bound(&subset, &weights).expect("lower bound");
                assert!(
                    lower_bound <= expected + 1e-12,
                    "inadmissible bound: seed={seed} subset={subset:?} bound={lower_bound} expected={expected}"
                );
                let actual = solver
                    .exact_best_cost(
                        &subset,
                        &weights,
                        &mut PredictiveMemoMap::default(),
                        &mut ExactSearchScratch::new(),
                        0,
                    )
                    .expect("optimized exact cost");
                assert!(
                    (actual - expected).abs() <= 1e-12,
                    "seed={seed} subset={subset:?} expected={expected} actual={actual}"
                );
            }
        }
    }

    #[test]
    fn heuristic_lookahead_ranking_matches_randomized_slow_reference() {
        let mut solver = test_solver(&[
            "cigar", "rebut", "sissy", "humph", "awake", "blush", "focal", "evade",
        ]);
        solver.config.exact_threshold = 2;
        solver.config.exact_exhaustive_threshold = 2;
        solver.config.lookahead_reply_pool = solver.guesses.len();
        solver.config.medium_state_lookahead_reply_pool = solver.guesses.len();
        solver.config.danger_reply_pool_bonus = 0;

        let mut random_state = 0x6a09_e667_f3bc_c909_u64;
        for case_index in 0..24 {
            let mut weights = Vec::with_capacity(solver.answers.len());
            for _ in 0..solver.answers.len() {
                let sample = next_test_u64(&mut random_state);
                weights.push(if sample.is_multiple_of(7) {
                    0.0
                } else {
                    ((sample >> 16) % 97 + 1) as f64
                });
            }
            let mut subset = (0..solver.answers.len())
                .filter(|_| next_test_u64(&mut random_state) & 3 != 0)
                .collect::<Vec<_>>();
            if subset.len() < 4 {
                subset = vec![0, 1, 2, 3, 4];
            }
            if subset.iter().all(|index| weights[*index] == 0.0) {
                weights[subset[0]] = 1.0;
            }

            let mut expected_ranking = (0..solver.guesses.len())
                .map(|guess_index| {
                    (
                        guess_index,
                        slow_lookahead_root_cost(&solver, guess_index, &subset, &weights),
                    )
                })
                .collect::<Vec<_>>();
            expected_ranking.sort_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| solver.guesses[left.0].cmp(&solver.guesses[right.0]))
            });

            let mut exact_memo = PredictiveMemoMap::default();
            let mut exact_scratch = ExactSearchScratch::new();
            let mut lookahead_memo = PredictiveMemoMap::default();
            let mut actual_ranking = (0..solver.guesses.len())
                .map(|guess_index| {
                    let cost = solver
                        .lookahead_cost_for_guess(
                            guess_index,
                            super::LookaheadCostContext {
                                subset: &subset,
                                weights: &weights,
                                expanded: false,
                                exact_memo: &mut exact_memo,
                                exact_scratch: &mut exact_scratch,
                                lookahead_memo: &mut lookahead_memo,
                            },
                        )
                        .expect("optimized lookahead cost");
                    (guess_index, cost)
                })
                .collect::<Vec<_>>();
            actual_ranking.sort_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| solver.guesses[left.0].cmp(&solver.guesses[right.0]))
            });

            for ((actual_index, actual_cost), (expected_index, expected_cost)) in
                actual_ranking.iter().zip(&expected_ranking)
            {
                assert_eq!(
                    actual_index, expected_index,
                    "case={case_index} subset={subset:?} weights={weights:?}"
                );
                assert!(
                    (actual_cost - expected_cost).abs() <= 1e-12
                        || (actual_cost.is_infinite() && expected_cost.is_infinite()),
                    "case={case_index} guess={} expected={expected_cost} actual={actual_cost}",
                    solver.guesses[*actual_index]
                );
            }
        }
    }

    #[test]
    fn predictive_recursion_skips_zero_mass_branches_without_nan() {
        let corpus = ["cigar", "rebut", "sissy", "humph", "awake", "blush"];
        let mut witness = None;
        'outer: for guess in corpus {
            for left_index in 0..corpus.len() {
                for right_index in (left_index + 1)..corpus.len() {
                    if corpus[left_index] != guess
                        && corpus[right_index] != guess
                        && score_guess(guess, corpus[left_index])
                            == score_guess(guess, corpus[right_index])
                    {
                        witness = Some((guess, corpus[left_index], corpus[right_index]));
                        break 'outer;
                    }
                }
            }
        }
        let (guess, zero_left, zero_right) = witness.expect("zero-mass branch witness");
        let mut solver = test_solver(&[guess, zero_left, zero_right]);
        solver.config.exact_threshold = 3;
        solver.config.exact_exhaustive_threshold = 3;
        let subset = vec![0, 1, 2];
        let weights = vec![1.0, 0.0, 0.0];

        let exact = solver
            .exact_best_cost(
                &subset,
                &weights,
                &mut PredictiveMemoMap::default(),
                &mut ExactSearchScratch::new(),
                0,
            )
            .expect("zero-mass branches do not affect expected exact cost");
        assert_eq!(exact, 1.0);

        let lookahead = solver
            .lookahead_cost_for_guess(
                0,
                super::LookaheadCostContext {
                    subset: &subset,
                    weights: &weights,
                    expanded: false,
                    exact_memo: &mut PredictiveMemoMap::default(),
                    exact_scratch: &mut ExactSearchScratch::new(),
                    lookahead_memo: &mut PredictiveMemoMap::default(),
                },
            )
            .expect("zero-mass branches do not fail lookahead");
        assert!(lookahead.is_finite());
    }

    #[test]
    fn lookahead_candidates_include_secondary_rankings() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let suggestions = vec![
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "cigar".into(),
                entropy: 3.0,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 5,
                largest_non_green_bucket_mass: 0.40,
                large_non_green_bucket_count: 2,
                dangerous_mass_bucket_count: 2,
                non_green_mass_in_large_buckets: 0.40,
                proxy_cost: Some(1.0),
                large_state_score: Some(1.0),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "rebut".into(),
                entropy: 5.0,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 4,
                largest_non_green_bucket_mass: 0.35,
                large_non_green_bucket_count: 1,
                dangerous_mass_bucket_count: 1,
                non_green_mass_in_large_buckets: 0.35,
                proxy_cost: Some(1.2),
                large_state_score: Some(0.9),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "sissy".into(),
                entropy: 2.5,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 1,
                largest_non_green_bucket_mass: 0.10,
                large_non_green_bucket_count: 0,
                dangerous_mass_bucket_count: 0,
                non_green_mass_in_large_buckets: 0.0,
                proxy_cost: Some(1.3),
                large_state_score: Some(0.8),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "humph".into(),
                entropy: 2.0,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 3,
                largest_non_green_bucket_mass: 0.15,
                large_non_green_bucket_count: 1,
                dangerous_mass_bucket_count: 1,
                non_green_mass_in_large_buckets: 0.15,
                proxy_cost: Some(1.4),
                large_state_score: Some(0.7),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
        ];

        let candidates = solver
            .collect_lookahead_candidates(&suggestions, 32, false, 1)
            .expect("candidates");

        assert!(candidates.contains(solver.guess_index.get("cigar").expect("cigar")));
        assert!(candidates.contains(solver.guess_index.get("rebut").expect("rebut")));
        assert!(candidates.contains(solver.guess_index.get("sissy").expect("sissy")));
    }

    #[test]
    fn suggestion_tie_breaks_keep_trap_signals() {
        let safer = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "alpha".into(),
            entropy: 3.0,
            solve_probability: 0.0,
            expected_remaining: 2.0,
            force_in_two: false,
            known_absent_letter_hits: 0,
            worst_non_green_bucket_size: 3,
            largest_non_green_bucket_mass: 0.20,
            large_non_green_bucket_count: 1,
            dangerous_mass_bucket_count: 1,
            non_green_mass_in_large_buckets: 0.20,
            proxy_cost: Some(2.0),
            large_state_score: Some(1.0),
            posterior_answer_probability: 0.0,
            lookahead_cost: Some(3.0),
            exact_cost: Some(3.0),
        };
        let trap_heavier = Suggestion {
            value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
            finite_value: None,
            word: "bravo".into(),
            large_non_green_bucket_count: 3,
            dangerous_mass_bucket_count: 2,
            non_green_mass_in_large_buckets: 0.45,
            ..safer.clone()
        };
        assert_eq!(
            compare_suggestions_for_state(&safer, &trap_heavier, false),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            compare_lookahead(&safer, &trap_heavier, false),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            compare_exact_costs(
                &safer,
                &trap_heavier,
                safer.exact_cost,
                trap_heavier.exact_cost,
                false
            ),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn medium_state_uses_deeper_force_in_two_scan_and_pools() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake"]);
        solver.config.lookahead_root_force_in_two_scan = 2;
        solver.config.medium_state_force_in_two_scan = 5;
        solver.config.medium_state_lookahead_threshold = 80;
        solver.config.lookahead_candidate_pool = 12;
        solver.config.medium_state_lookahead_candidate_pool = 36;
        solver.config.lookahead_reply_pool = 6;
        solver.config.medium_state_lookahead_reply_pool = 18;

        assert_eq!(solver.force_in_two_scan_for_state(120), 2);
        assert_eq!(solver.force_in_two_scan_for_state(72), 5);
        assert_eq!(solver.lookahead_candidate_pool_for_state(120), 12);
        assert_eq!(solver.lookahead_candidate_pool_for_state(72), 36);
        assert_eq!(solver.lookahead_reply_pool_for_state(120), 6);
        assert_eq!(solver.lookahead_reply_pool_for_state(72), 18);
    }

    #[test]
    fn dangerous_states_escalate_but_safe_states_do_not() {
        let config = PriorConfig::default();
        let safe = StateDangerAssessment {
            danger_score: 0.30,
            dangerous_lookahead: false,
            dangerous_exact: false,
        };
        let dangerous = StateDangerAssessment {
            danger_score: 0.90,
            dangerous_lookahead: true,
            dangerous_exact: true,
        };
        assert!(matches!(
            predictive_search_mode(&config, config.lookahead_threshold + 32, safe),
            PredictiveSearchMode::ProxyOnly
        ));
        assert!(matches!(
            predictive_search_mode(&config, config.exact_threshold + 8, dangerous),
            PredictiveSearchMode::EscalatedExact
        ));
    }

    #[test]
    fn registered_danger_feature_definitions_change_the_declared_score() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let subset = vec![0, 1, 2, 3];
        let weights = vec![0.4, 0.3, 0.2, 0.1];
        let mut metrics = solver.score_guess_metrics_for_subset(&subset, &weights);
        metrics[0].force_in_two = false;
        metrics[1].force_in_two = false;
        metrics[0].largest_non_green_bucket_mass = 0.20;
        metrics[1].largest_non_green_bucket_mass = 0.29;
        metrics[0].worst_non_green_bucket_size = 2;
        metrics[1].worst_non_green_bucket_size = 4;
        metrics[0].high_mass_ambiguous_bucket_count = 2;

        solver.config.danger_top_concentration_w = 1.0;
        solver.config.danger_bucket_mass_w = 0.0;
        solver.config.danger_bucket_ratio_w = 0.0;
        solver.config.danger_ambiguous_w = 0.0;
        solver.config.danger_disagreement_w = 0.0;
        solver.config.danger_posterior_window = 1;
        let top_one = solver
            .assess_subset_danger(&subset, &weights, 1.0, &metrics)
            .danger_score;
        solver.config.danger_posterior_window = 3;
        let top_three = solver
            .assess_subset_danger(&subset, &weights, 1.0, &metrics)
            .danger_score;
        assert!((top_one - 0.4).abs() <= 1e-12);
        assert!((top_three - 0.9).abs() <= 1e-12);

        solver.config.danger_top_concentration_w = 0.0;
        solver.config.danger_disagreement_w = 1.0;
        solver.config.danger_candidate_window = 1;
        let no_comparison = solver
            .assess_subset_danger(&subset, &weights, 1.0, &metrics)
            .danger_score;
        solver.config.danger_candidate_window = 2;
        solver.config.danger_mass_disagreement_threshold = 0.10;
        solver.config.danger_size_disagreement_threshold = 3;
        let below_cutoffs = solver
            .assess_subset_danger(&subset, &weights, 1.0, &metrics)
            .danger_score;
        solver.config.danger_mass_disagreement_threshold = 0.08;
        let mass_disagreement = solver
            .assess_subset_danger(&subset, &weights, 1.0, &metrics)
            .danger_score;
        solver.config.danger_mass_disagreement_threshold = 0.10;
        solver.config.danger_size_disagreement_threshold = 2;
        let size_disagreement = solver
            .assess_subset_danger(&subset, &weights, 1.0, &metrics)
            .danger_score;
        assert_eq!(no_comparison, 0.0);
        assert_eq!(below_cutoffs, 0.0);
        assert_eq!(mass_disagreement, 1.0);
        assert_eq!(size_disagreement, 1.0);

        solver.config.danger_disagreement_w = 0.0;
        solver.config.danger_ambiguous_w = 1.0;
        solver.config.danger_ambiguity_saturation_count = 4;
        let half_saturated = solver
            .assess_subset_danger(&subset, &weights, 1.0, &metrics)
            .danger_score;
        solver.config.danger_ambiguity_saturation_count = 2;
        let saturated = solver
            .assess_subset_danger(&subset, &weights, 1.0, &metrics)
            .danger_score;
        assert!((half_saturated - 0.5).abs() <= 1e-12);
        assert_eq!(saturated, 1.0);
    }

    #[test]
    fn declared_search_policy_modes_override_staged_escalation() {
        let dangerous = StateDangerAssessment {
            danger_score: 0.90,
            dangerous_lookahead: true,
            dangerous_exact: true,
        };
        let mut config = PriorConfig {
            search_policy_mode: crate::config::SearchPolicyMode::ProxyOnly,
            ..PriorConfig::default()
        };
        assert!(matches!(
            predictive_search_mode(&config, 8, dangerous),
            PredictiveSearchMode::ProxyOnly
        ));
        config.search_policy_mode = crate::config::SearchPolicyMode::ProxyWithExactEndgame;
        assert!(matches!(
            predictive_search_mode(&config, config.exact_threshold + 8, dangerous),
            PredictiveSearchMode::ProxyOnly
        ));
        assert!(matches!(
            predictive_search_mode(&config, config.exact_exhaustive_threshold, dangerous),
            PredictiveSearchMode::Exact(ExactSuggestionMode::Exhaustive)
        ));
    }

    #[test]
    fn second_guess_coverage_is_independent_of_exact_search_threshold() {
        let mut config = PriorConfig {
            exact_threshold: 64,
            second_guess_coverage_min_survivors: 65,
            second_guess_coverage_max_survivors: 80,
            ..PriorConfig::default()
        };
        assert!(!should_use_second_guess_coverage(&config, 12, 1));
        assert!(should_use_second_guess_coverage(&config, 72, 1));
        assert!(!should_use_second_guess_coverage(&config, 81, 1));
        assert!(!should_use_second_guess_coverage(&config, 72, 2));
        config.exact_threshold = 0;
        assert!(should_use_second_guess_coverage(&config, 72, 1));
    }

    #[test]
    fn second_guess_coverage_pool_is_an_exact_cap() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        solver.config.second_guess_coverage_pool = 2;
        let subset = (0..solver.answers.len()).collect::<Vec<_>>();
        let weights = vec![1.0; solver.answers.len()];
        let metrics = solver.score_guess_metrics_for_subset(&subset, &weights);
        assert!(metrics.len() > solver.config.second_guess_coverage_pool);
        let coverage = solver
            .medium_second_guess_coverage(&subset, &weights, &metrics)
            .expect("coverage");
        assert_eq!(coverage.len(), solver.config.second_guess_coverage_pool);
    }

    #[test]
    fn pool_expansion_only_applies_when_enabled() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let suggestions = vec![
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "cigar".into(),
                entropy: 3.2,
                solve_probability: 0.0,
                expected_remaining: 2.0,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 4,
                largest_non_green_bucket_mass: 0.30,
                large_non_green_bucket_count: 2,
                dangerous_mass_bucket_count: 1,
                non_green_mass_in_large_buckets: 0.30,
                proxy_cost: Some(1.00),
                large_state_score: Some(1.00),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "rebut".into(),
                entropy: 3.1,
                solve_probability: 0.0,
                expected_remaining: 2.1,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 4,
                largest_non_green_bucket_mass: 0.31,
                large_non_green_bucket_count: 2,
                dangerous_mass_bucket_count: 1,
                non_green_mass_in_large_buckets: 0.31,
                proxy_cost: Some(1.01),
                large_state_score: Some(0.99),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "sissy".into(),
                entropy: 3.0,
                solve_probability: 0.0,
                expected_remaining: 2.2,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 4,
                largest_non_green_bucket_mass: 0.32,
                large_non_green_bucket_count: 2,
                dangerous_mass_bucket_count: 1,
                non_green_mass_in_large_buckets: 0.32,
                proxy_cost: Some(1.02),
                large_state_score: Some(0.98),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
            Suggestion {
                value_kind: crate::predictive::types::SuggestionValueKind::Proxy,
                finite_value: None,
                word: "humph".into(),
                entropy: 2.9,
                solve_probability: 0.0,
                expected_remaining: 2.3,
                force_in_two: false,
                known_absent_letter_hits: 0,
                worst_non_green_bucket_size: 4,
                largest_non_green_bucket_mass: 0.33,
                large_non_green_bucket_count: 2,
                dangerous_mass_bucket_count: 1,
                non_green_mass_in_large_buckets: 0.33,
                proxy_cost: Some(1.03),
                large_state_score: Some(0.97),
                posterior_answer_probability: 0.0,
                lookahead_cost: None,
                exact_cost: None,
            },
        ];
        let assessment = StateDangerAssessment {
            danger_score: 0.9,
            dangerous_lookahead: true,
            dangerous_exact: true,
        };

        assert_eq!(
            solver.expanded_pool_size(&suggestions, 2, true, false, assessment),
            2
        );
        assert!(solver.expanded_pool_size(&suggestions, 2, true, true, assessment) > 2);
        let safe = StateDangerAssessment {
            danger_score: 0.0,
            dangerous_lookahead: false,
            dangerous_exact: false,
        };
        let mut scaled = suggestions.clone();
        for (index, suggestion) in scaled.iter_mut().enumerate() {
            suggestion.large_state_score = suggestion.large_state_score.map(|score| score * 100.0);
            suggestion.proxy_cost = Some(1.0 + index as f64 * 0.2);
        }
        assert_eq!(
            solver.expanded_pool_size(&suggestions, 2, true, true, safe),
            4
        );
        assert_eq!(solver.expanded_pool_size(&scaled, 2, true, true, safe), 2);
        assert_eq!(solver.expanded_pool_size(&scaled, 2, false, true, safe), 2);
        scaled.sort_by(|left, right| super::compare_suggestions_for_state(left, right, true));
        assert_eq!(
            scaled.iter().map(|row| &row.word).collect::<Vec<_>>(),
            suggestions.iter().map(|row| &row.word).collect::<Vec<_>>()
        );
        solver.config.pool_tight_gap_threshold *= 100.0;
        solver.config.pool_medium_gap_threshold *= 100.0;
        assert_eq!(solver.expanded_pool_size(&scaled, 2, true, true, safe), 4);
        // Restoring the split-score expansion also changes the unscaled proxy-cost branch.
        assert_eq!(solver.expanded_pool_size(&scaled, 2, false, true, safe), 4);
    }

    #[test]
    fn force_in_two_detects_unique_non_green_partition() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake", "blush"]);
        let subset = (0..solver.answers.len()).collect::<Vec<_>>();
        let weights = vec![1.0; solver.answers.len()];
        let metrics = solver.score_guess_metrics_for_subset(&subset, &weights);
        assert!(
            metrics.iter().any(|metric| metric.force_in_two),
            "expected at least one force-in-two witness"
        );
    }

    #[test]
    fn force_in_two_rejects_split_with_multi_answer_non_green_bucket() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake", "blush"]);
        let subset = (0..solver.answers.len()).collect::<Vec<_>>();
        let weights = vec![1.0; solver.answers.len()];
        let metrics = solver.score_guess_metrics_for_subset(&subset, &weights);
        assert!(
            metrics.iter().any(|metric| !metric.force_in_two),
            "expected at least one non-force-in-two witness"
        );
    }

    #[test]
    fn entropy_algebra_matches_probability_formula() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake", "blush"]);
        let subset = vec![0, 1, 2, 3];
        let weights = vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0];
        let total_weight = subset.iter().map(|index| weights[*index]).sum::<f64>();
        let metric = solver.score_guess_metrics(
            0,
            &mut super::GuessMetricScratch::new(),
            super::GuessMetricContext {
                subset: &subset,
                weights: &weights,
                total_weight,
                posterior_answer_probability: 0.0,
            },
        );
        let mut masses = HashMap::<u8, f64>::new();
        for answer_index in &subset {
            let pattern = solver.answer_pattern(0, *answer_index);
            *masses.entry(pattern).or_insert(0.0) += weights[*answer_index];
        }
        let reference = masses
            .values()
            .map(|mass| {
                let probability = *mass / total_weight;
                -(probability * probability.log2())
            })
            .sum::<f64>();
        assert!((metric.entropy - reference).abs() <= 1e-12);
    }

    #[test]
    fn normalized_concentration_penalty_prefers_smoother_partitions() {
        assert_eq!(super::normalized_concentration_penalty(0.0, 0.0, 0), 0.0);
        assert_eq!(super::normalized_concentration_penalty(1.0, 1.0, 1), 0.0);
        let smooth = super::normalized_concentration_penalty(1.0, 0.25 * 0.25 * 4.0, 4);
        let spiky =
            super::normalized_concentration_penalty(1.0, 0.70 * 0.70 + 0.10 * 0.10 * 3.0, 4);
        assert_eq!(smooth, 0.0);
        assert!(spiky > smooth);
        assert!(spiky <= 1.0);
    }

    #[test]
    fn weighted_proxy_child_floor_respects_skewed_mass() {
        let skewed = super::weighted_proxy_child_floor(1.0, 0.99);
        let uniform = super::weighted_proxy_child_floor(1.0, 0.5);
        assert!((skewed - 1.01).abs() <= 1e-12);
        assert!((uniform - 1.5).abs() <= 1e-12);
        assert!(skewed < uniform);
    }

    #[test]
    fn rolling_checkpoint_namespace_changes_with_source_identity() {
        let first = super::rolling_checkpoint_fingerprint("same-config", "source-a");
        let second = super::rolling_checkpoint_fingerprint("same-config", "source-b");
        let repeat = super::rolling_checkpoint_fingerprint("same-config", "source-a");
        assert_ne!(first, second);
        assert_eq!(first, repeat);
    }

    #[test]
    fn zero_mass_buckets_do_not_change_probability_concentration() {
        let solver = test_solver(&["cigar", "rebut", "sissy"]);
        assert_ne!(score_guess("cigar", "rebut"), score_guess("cigar", "sissy"));
        let weights = vec![1.0, 1.0, 0.0];
        let positive_only = solver.score_guess_metrics_for_subset(&[0, 1], &weights);
        let with_zero_mass_bucket = solver.score_guess_metrics_for_subset(&[0, 1, 2], &weights);
        assert_eq!(
            positive_only[0].smoothness_penalty,
            with_zero_mass_bucket[0].smoothness_penalty
        );
    }

    #[test]
    fn orthogonal_lookahead_penalties_grow_with_multiple_risk_signals() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let mild = solver.aggregate_lookahead_trap_penalty(0.20, 1, 1, 0.20);
        let severe = solver.aggregate_lookahead_trap_penalty(0.20, 3, 2, 0.45);
        let expected_mild = (solver.config.lookahead_trap_penalty * 0.20)
            + solver.config.lookahead_large_bucket_penalty
            + solver.config.lookahead_dangerous_mass_penalty
            + (solver.config.lookahead_large_bucket_mass_penalty * 0.20);
        assert!((mild - expected_mild).abs() <= 1e-12);
        assert!(severe > mild);
    }

    #[test]
    fn reply_bucket_ratio_penalty_is_independent_of_branch_mass() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let subset = (0..solver.answers.len()).collect::<Vec<_>>();
        let weights = vec![1.0; solver.answers.len()];
        let metric = solver
            .score_guess_metrics_for_subset(&subset, &weights)
            .into_iter()
            .next()
            .expect("metric");
        solver.config.lookahead_trap_penalty = 0.0;
        solver.config.lookahead_large_bucket_penalty = 0.0;
        solver.config.lookahead_dangerous_mass_penalty = 0.0;
        solver.config.lookahead_large_bucket_mass_penalty = 0.0;
        solver.config.lookahead_worst_bucket_ratio_penalty = 0.75;

        let expected = 0.75 * metric.worst_non_green_bucket_size as f64 / subset.len() as f64;
        assert!((solver.lookahead_reply_penalty(&metric, subset.len()) - expected).abs() <= 1e-12);
    }

    #[test]
    fn ambiguous_mass_threshold_controls_proxy_feature() {
        let mut solver = test_solver(&["bakes", "cakes", "fakes", "lakes", "makes"]);
        let subset = (0..solver.answers.len()).collect::<Vec<_>>();
        let weights = vec![0.60, 0.10, 0.10, 0.10, 0.10];

        solver.config.ambiguous_mass_threshold = 0.10;
        let low_threshold = solver.score_guess_metrics_for_subset(&subset, &weights);
        solver.config.ambiguous_mass_threshold = 0.50;
        let high_threshold = solver.score_guess_metrics_for_subset(&subset, &weights);

        assert!(
            low_threshold[0].high_mass_ambiguous_bucket_count
                > high_threshold[0].high_mass_ambiguous_bucket_count
        );
    }

    #[test]
    fn danger_score_is_invariant_to_common_weight_scale() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake"]);
        let state =
            solver.initial_state(chrono::NaiveDate::from_ymd_opt(2026, 1, 1).expect("date"));
        let metrics = solver.score_guess_metrics_for_subset(&state.surviving, &state.weights);
        let baseline = solver.assess_state_danger(&state, &metrics).danger_score;
        solver.config.danger_top_concentration_w *= 2.0;
        solver.config.danger_bucket_mass_w *= 2.0;
        solver.config.danger_bucket_ratio_w *= 2.0;
        solver.config.danger_ambiguous_w *= 2.0;
        solver.config.danger_disagreement_w *= 2.0;
        let scaled = solver.assess_state_danger(&state, &metrics).danger_score;
        assert!((baseline - scaled).abs() <= 1e-12);
    }

    #[test]
    fn heuristic_lookahead_child_does_not_double_count_reply_guess() {
        let mut solver = test_solver(&["cigar", "rebut", "sissy", "humph", "awake"]);
        solver.config.exact_exhaustive_threshold = 0;
        solver.config.lookahead_reply_pool = solver.guesses.len();
        solver.config.medium_state_lookahead_reply_pool = solver.guesses.len();
        solver.config.danger_reply_pool_bonus = 0;
        solver.config.lookahead_trap_penalty = 0.0;
        solver.config.lookahead_worst_bucket_ratio_penalty = 0.0;
        solver.config.lookahead_large_bucket_penalty = 0.0;
        solver.config.lookahead_dangerous_mass_penalty = 0.0;
        solver.config.lookahead_large_bucket_mass_penalty = 0.0;

        let subset = (0..solver.answers.len()).collect::<Vec<_>>();
        let weights = vec![1.0; solver.answers.len()];
        let expected = solver
            .score_guess_metrics_for_subset(&subset, &weights)
            .into_iter()
            .filter(|metric| super::search::reply_guess_makes_progress(metric, subset.len()))
            .map(|metric| metric.proxy_cost)
            .fold(f64::INFINITY, f64::min);
        let mut exact_memo = PredictiveMemoMap::default();
        let mut exact_scratch = ExactSearchScratch::new();
        let mut lookahead_memo = PredictiveMemoMap::default();
        let actual = solver
            .lookahead_child_value(
                &subset,
                &weights,
                false,
                &mut exact_memo,
                &mut exact_scratch,
                &mut lookahead_memo,
            )
            .expect("heuristic child value");

        assert!((actual - expected).abs() <= 1e-12);
    }

    #[test]
    fn heuristic_lookahead_excludes_inert_child_reply() {
        let mut solver =
            test_solver_with_answer_count(&["cigar", "rebut", "sissy", "humph", "zzzzz"], 4);
        solver.config.exact_exhaustive_threshold = 0;
        solver.config.lookahead_reply_pool = solver.guesses.len();
        solver.config.medium_state_lookahead_reply_pool = solver.guesses.len();
        solver.config.danger_reply_pool_bonus = 0;
        solver.config.lookahead_trap_penalty = 0.0;
        solver.config.lookahead_worst_bucket_ratio_penalty = 0.0;
        solver.config.lookahead_large_bucket_penalty = 0.0;
        solver.config.lookahead_dangerous_mass_penalty = 0.0;
        solver.config.lookahead_large_bucket_mass_penalty = 0.0;

        let subset = (0..solver.answers.len()).collect::<Vec<_>>();
        let weights = vec![1.0; solver.answers.len()];
        let metrics = solver.score_guess_metrics_for_subset(&subset, &weights);
        let inert = metrics
            .iter()
            .find(|metric| solver.guesses[metric.guess_index] == "zzzzz")
            .expect("inert metric");
        assert!(!super::search::reply_guess_makes_progress(
            inert,
            subset.len()
        ));
        let expected = metrics
            .iter()
            .filter(|metric| super::search::reply_guess_makes_progress(metric, subset.len()))
            .map(|metric| metric.proxy_cost)
            .fold(f64::INFINITY, f64::min);
        let actual = solver
            .lookahead_child_value(
                &subset,
                &weights,
                false,
                &mut PredictiveMemoMap::default(),
                &mut ExactSearchScratch::new(),
                &mut PredictiveMemoMap::default(),
            )
            .expect("heuristic child value");
        assert!((actual - expected).abs() <= 1e-12);
    }

    #[test]
    fn detailed_run_tracks_step_diagnostics() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let run = solver
            .solve_target_from_state_detailed(
                "cigar",
                Solver::today(),
                Solver::today(),
                3,
                PredictiveBookUsage::Full,
            )
            .expect("detailed run");
        assert!(!run.steps.is_empty());
        assert!(!run.steps[0].top_suggestions.is_empty());
        assert!(run.steps[0].danger_score >= 0.0);
    }

    #[test]
    fn parallel_backtest_preserves_serial_game_order_and_results() {
        let solver = test_solver(&["cigar", "rebut", "sissy", "humph"]);
        let games = [
            NytDailyEntry {
                id: Some(1),
                solution: "cigar".to_string(),
                print_date: NaiveDate::from_ymd_opt(2026, 1, 2).expect("date"),
                days_since_launch: None,
                editor: None,
            },
            NytDailyEntry {
                id: Some(2),
                solution: "rebut".to_string(),
                print_date: NaiveDate::from_ymd_opt(2026, 1, 3).expect("date"),
                days_since_launch: None,
                editor: None,
            },
            NytDailyEntry {
                id: Some(3),
                solution: "sissy".to_string(),
                print_date: NaiveDate::from_ymd_opt(2026, 1, 4).expect("date"),
                days_since_launch: None,
                editor: None,
            },
        ];
        let references = games.iter().collect::<Vec<_>>();
        let parallel = solver
            .backtest_selected_games(&references, 3, PredictiveBookUsage::None)
            .expect("parallel backtest");
        let progress = std::sync::Mutex::new(Vec::new());
        let report_with_progress = solver
            .backtest_selected_games_with_progress(
                &references,
                3,
                PredictiveBookUsage::None,
                Some(&|completed, total| {
                    progress
                        .lock()
                        .expect("progress lock")
                        .push((completed, total));
                }),
            )
            .expect("parallel backtest with progress");
        let serial = games
            .iter()
            .map(|entry| solver.solve_backtest_entry(entry, 3, PredictiveBookUsage::None))
            .collect::<Result<Vec<_>, _>>()
            .expect("serial games");

        assert_eq!(
            report_with_progress.summary.canonical,
            parallel.summary.canonical
        );
        let mut progress = progress.into_inner().expect("progress values");
        progress.sort_unstable();
        assert_eq!(progress, vec![(1, 3), (2, 3), (3, 3)]);
        assert_eq!(parallel.runs.len(), serial.len());
        for (parallel_run, (serial_outcome, serial_run)) in parallel.runs.iter().zip(serial.iter())
        {
            assert_eq!(parallel_run.target, serial_run.target);
            assert_eq!(parallel_run.date, serial_run.date);
            assert_eq!(parallel_run.solved, serial_run.solved);
            assert_eq!(
                parallel_run
                    .steps
                    .iter()
                    .map(|step| (&step.guess, step.feedback))
                    .collect::<Vec<_>>(),
                serial_run
                    .steps
                    .iter()
                    .map(|step| (&step.guess, step.feedback))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                serial_outcome.guesses,
                (!serial_run.steps.is_empty()).then_some(serial_run.steps.len())
            );
        }
    }

    #[test]
    fn hard_case_selection_includes_high_posterior_trap_when_available() {
        let solver = test_solver(&["cigar", "cigap", "cigam", "rebut", "sissy", "humph"]);
        let spec = crate::experiments::default_diagnostic_suite()
            .expect("diagnostic suite")
            .hard_cases;
        let cases = solver
            .select_hard_case_targets(Solver::today(), 3, &spec)
            .expect("cases");
        assert!(
            cases
                .iter()
                .any(|(label, _)| label == "high_posterior_trap")
        );
    }

    #[test]
    fn benchmark_evidence_fresh_resume_reuses_profiles_and_rejects_matrix_changes() {
        let fixture = crate::test_support::TestDirectory::new("evidence-resume");
        let root = fixture.path().to_path_buf();
        let _ = fs::remove_dir_all(&root);
        let paths = ProjectPaths::new(&root);
        paths.ensure_layout().expect("fixture layout");
        fs::write(&paths.seed_guesses, "cigar\nrebut\nsissy\nhumph\n").expect("guesses");
        fs::write(&paths.seed_answers, "cigar\nrebut\nsissy\nhumph\n").expect("answers");
        fs::write(&paths.seed_reference_answers, "").expect("reference answers");
        fs::write(&paths.seed_sources, "").expect("seed sources");
        fs::write(&paths.manual_additions, "").expect("manual additions");
        fs::write(
            root.join("config/evaluation.toml"),
            "format_version = 1\ndevelopment_cutoff = \"2025-01-05\"\n\n[sealed_test]\nstart = \"2025-01-06\"\nend = \"2025-01-06\"\n",
        )
        .expect("evaluation policy");
        fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"evidence-fixture\"\n",
        )
        .expect("manifest");
        fs::write(root.join("Cargo.lock"), "").expect("lockfile");

        let solutions = ["cigar", "rebut", "sissy", "humph", "cigar"];
        let mut history = String::new();
        for (index, solution) in solutions.iter().enumerate() {
            let entry = NytDailyEntry {
                id: Some(index as u32 + 1),
                solution: (*solution).to_string(),
                print_date: NaiveDate::from_ymd_opt(2025, 1, index as u32 + 1)
                    .expect("history date"),
                days_since_launch: None,
                editor: None,
            };
            history.push_str(&serde_json::to_string(&entry).expect("history entry"));
            history.push('\n');
        }
        fs::write(&paths.raw_history, history).expect("history");

        let matrix_path = root.join("evidence-matrix.json");
        let matrix = r#"{
  "format_version": 1,
  "name": "toy-finite-evidence",
  "profiles": [
    {
      "id": "uniform",
      "description": "Uniform finite toy profile",
      "weight_mode": "uniform",
      "model_variant": "seed_plus_history",
      "artifact_mode": "disabled"
    },
    {
      "id": "weighted",
      "description": "Weighted finite toy profile",
      "weight_mode": "weighted",
      "model_variant": "seed_plus_history",
      "artifact_mode": "disabled"
    }
  ]
}"#;
        fs::write(&matrix_path, matrix).expect("matrix");

        let config = PriorConfig {
            search_policy_mode: crate::config::SearchPolicyMode::FiniteFast,
            ..PriorConfig::default()
        };
        let selection = EvidenceDateSelection::Range(
            DateRange::new(
                NaiveDate::from_ymd_opt(2025, 1, 2).expect("date"),
                NaiveDate::from_ymd_opt(2025, 1, 3).expect("date"),
            )
            .expect("selection"),
        );
        let selected_date_count = match selection {
            EvidenceDateSelection::Range(range) => range.days() as usize,
            EvidenceDateSelection::RollingFolds => unreachable!("fixture uses a range"),
        };
        let budget = EvidenceResourceBudget {
            maximum_seconds: 60,
            maximum_memory_mb: 4_096,
        };
        let checkpoint_path = root.join("evidence-checkpoint.json");
        let first = Solver::build_development_evidence_with_selection(
            &paths,
            &config,
            selection,
            1,
            budget,
            Some(&matrix_path),
            Some(&checkpoint_path),
        )
        .expect("fresh evidence run");
        first
            .validate_identity()
            .expect("complete evidence validation");
        let markdown =
            Solver::render_development_evidence_markdown(&first).expect("render evidence");
        assert!(markdown.contains("--evidence <source-json>"));
        assert!(!markdown.contains("development-2026-06-17.json"));
        assert!(!markdown.contains("docs/generated/predictive-evidence.md"));
        assert!(
            first.baselines.iter().all(|baseline| {
                baseline.result.session_fallback_cold_ms.is_none()
                    && baseline.result.session_fallback_warm_ms.is_none()
            }),
            "artifact-free finite profiles must not benchmark unused session books"
        );
        let mut corrupt = first.clone();
        corrupt.baselines[0].result.posterior_calibration[0].total_states += 1;
        assert!(corrupt.validate_identity().is_err());
        let mut obsolete = first.clone();
        obsolete.schema_version -= 1;
        assert!(obsolete.validate_identity().is_err());
        let checkpoint: serde_json::Value =
            serde_json::from_slice(&fs::read(&checkpoint_path).expect("checkpoint bytes"))
                .expect("checkpoint JSON");
        assert_eq!(
            checkpoint["baselines"]
                .as_array()
                .expect("checkpoint baselines")
                .len(),
            2,
            "fresh run must persist every completed profile"
        );

        let resumed = Solver::build_development_evidence_with_selection(
            &paths,
            &config,
            selection,
            1,
            budget,
            Some(&matrix_path),
            Some(&checkpoint_path),
        )
        .expect("resumed evidence run");
        assert_eq!(first.selected_ranges, resumed.selected_ranges);
        assert_eq!(first.evaluation_selection, resumed.evaluation_selection);
        assert_eq!(first.matrix_source, resumed.matrix_source);
        assert_eq!(first.matrix_fingerprint, resumed.matrix_fingerprint);
        assert_eq!(first.profile_ids, resumed.profile_ids);
        assert_eq!(
            first.reference_profile_id, resumed.reference_profile_id,
            "reference profile must survive resume"
        );
        assert_eq!(
            serde_json::to_value(&first.baselines).expect("fresh baselines JSON"),
            serde_json::to_value(&resumed.baselines).expect("resumed baselines JSON"),
            "resume must preserve per-profile configs, outcomes, and metrics"
        );
        let expected_total_games = first.profile_ids.len() * selected_date_count;
        let observed_total_games = resumed
            .baselines
            .iter()
            .map(|baseline| baseline.result.backtest.canonical.scheduled_games)
            .sum::<usize>();
        assert_eq!(observed_total_games, expected_total_games);

        let mut partial_checkpoint = checkpoint.clone();
        partial_checkpoint["baselines"]
            .as_array_mut()
            .expect("checkpoint baselines")
            .truncate(1);
        fs::write(
            &checkpoint_path,
            serde_json::to_vec(&partial_checkpoint).expect("partial checkpoint JSON"),
        )
        .expect("partial checkpoint");
        let partial_resumed = Solver::build_development_evidence_with_selection(
            &paths,
            &config,
            selection,
            1,
            budget,
            Some(&matrix_path),
            Some(&checkpoint_path),
        )
        .expect("resume unfinished matrix");
        assert_eq!(partial_resumed.baselines.len(), first.baselines.len());
        assert_eq!(
            serde_json::to_value(&partial_resumed.baselines[0]).expect("retained profile"),
            serde_json::to_value(&first.baselines[0]).expect("original profile"),
            "partial resume must retain the completed profile, including timings"
        );
        for (expected, actual) in first.baselines.iter().zip(&partial_resumed.baselines) {
            assert_eq!(expected.config_fingerprint, actual.config_fingerprint);
            assert_eq!(
                expected.result.backtest.canonical,
                actual.result.backtest.canonical
            );
            assert_eq!(
                expected
                    .result
                    .games
                    .iter()
                    .map(|game| game.outcome)
                    .collect::<Vec<_>>(),
                actual
                    .result
                    .games
                    .iter()
                    .map(|game| game.outcome)
                    .collect::<Vec<_>>()
            );
        }

        let mut standalone_matrix: serde_json::Value =
            serde_json::from_str(matrix).expect("matrix JSON");
        standalone_matrix["profiles"]
            .as_array_mut()
            .expect("profiles")
            .truncate(1);
        let standalone_path = root.join("evidence-matrix-uniform.json");
        fs::write(
            &standalone_path,
            serde_json::to_vec(&standalone_matrix).expect("standalone matrix JSON"),
        )
        .expect("standalone matrix");
        let standalone = Solver::build_development_evidence_with_selection(
            &paths,
            &config,
            selection,
            1,
            budget,
            Some(&standalone_path),
            None,
        )
        .expect("standalone profile run");
        let combined = &first.baselines[0];
        let isolated = &standalone.baselines[0];
        assert_eq!(
            combined.effective_config_toml,
            isolated.effective_config_toml
        );
        assert_eq!(combined.config_fingerprint, isolated.config_fingerprint);
        assert_eq!(
            combined.result.backtest.canonical,
            isolated.result.backtest.canonical
        );
        assert_eq!(
            combined
                .result
                .games
                .iter()
                .map(|game| game.outcome)
                .collect::<Vec<_>>(),
            isolated
                .result
                .games
                .iter()
                .map(|game| game.outcome)
                .collect::<Vec<_>>()
        );

        let changed_matrix =
            matrix.replace("Weighted finite toy profile", "Changed finite toy profile");
        fs::write(&matrix_path, changed_matrix).expect("changed matrix");
        let error = Solver::build_development_evidence_with_selection(
            &paths,
            &config,
            selection,
            1,
            budget,
            Some(&matrix_path),
            Some(&checkpoint_path),
        )
        .expect_err("changed matrix must invalidate the checkpoint");
        assert!(
            error
                .to_string()
                .contains("different source, config, plan, or matrix inputs"),
            "unexpected matrix identity error: {error:#}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn exact_search_errors_when_no_guess_shrinks_subset() {
        let corpus = ["cigar", "rebut", "sissy", "humph", "awake", "blush"];
        let mut witness = None;
        'outer: for guess in corpus {
            for left_index in 0..corpus.len() {
                for right_index in (left_index + 1)..corpus.len() {
                    if score_guess(guess, corpus[left_index])
                        == score_guess(guess, corpus[right_index])
                    {
                        witness = Some((
                            guess.to_string(),
                            corpus[left_index].to_string(),
                            corpus[right_index].to_string(),
                        ));
                        break 'outer;
                    }
                }
            }
        }
        let witness = witness.expect("need a non-splitting witness");
        let guesses = vec![witness.0.clone()];
        let answers = vec![
            AnswerRecord {
                word: witness.1.clone(),
                in_seed: true,
                manual_entry: false,
                manual_weight: 1.0,
                history_dates: Vec::new(),
            },
            AnswerRecord {
                word: witness.2.clone(),
                in_seed: true,
                manual_entry: false,
                manual_weight: 1.0,
                history_dates: Vec::new(),
            },
        ];
        let fixture = crate::test_support::TestDirectory::new("solver-fixture");
        let pattern_root = fixture.path().to_path_buf();
        let _ = std::fs::remove_dir_all(&pattern_root);
        std::fs::create_dir_all(&pattern_root).expect("pattern root");
        let pattern_table =
            PatternTable::load_or_build_at(&pattern_root.join("pattern.bin"), &guesses, &answers)
                .expect("pattern table");
        let solver = Solver {
            config: PriorConfig::default(),
            mode: WeightMode::Uniform,
            variant: ModelVariant::SeedPlusHistory,
            data: std::sync::Arc::new(crate::solver::SolverData::new(
                guesses.clone(),
                answers,
                guesses.len(),
                Vec::new(),
                pattern_table,
                guesses
                    .iter()
                    .enumerate()
                    .map(|(index, guess)| (guess.clone(), index))
                    .collect::<HashMap<_, _>>(),
            )),
            artifact_dir: pattern_root.join("predictive"),
            session_opener_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_reply_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            session_third_cache: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            identity_cache: Default::default(),
            test_fixture: Some(std::sync::Arc::new(fixture)),
        };
        let mut memo = PredictiveMemoMap::default();
        let mut scratch = ExactSearchScratch::new();
        let error = solver
            .exact_best_cost(&[0, 1], &[1.0, 1.0], &mut memo, &mut scratch, 0)
            .expect_err("no shrinking guess should error");
        assert!(error.to_string().contains("no valid exact guess found"));
        assert!(memo.is_empty());
        let _ = std::fs::remove_dir_all(&pattern_root);
    }
}
