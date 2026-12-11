use super::*;

impl WordleGuiApp {
    pub(super) fn show_policy_panel(&mut self, ui: &mut egui::Ui) {
        let compact = is_compact_layout(ui.available_width());
        if compact {
            self.show_search_allocation_card(ui);
            ui.add_space(12.0);
            self.show_predictive_contract_card(ui);
        } else {
            let gutter = 16.0;
            let col_w = ((ui.available_width() - gutter) * 0.5).max(260.0);
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gutter;
                ui.allocate_ui_with_layout(
                    egui::vec2(col_w, 0.0),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.set_width(col_w);
                        self.show_search_allocation_card(ui);
                    },
                );
                ui.allocate_ui_with_layout(
                    egui::vec2(col_w, 0.0),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.set_width(col_w);
                        self.show_predictive_contract_card(ui);
                    },
                );
            });
        }

        ui.add_space(14.0);
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::semibold_text(
                ui,
                "Identity & staleness",
                16.0,
                theme::INK_PRIMARY,
            ));
            ui.add_space(8.0);
            if self.predictive_model_metadata.is_empty() {
                ui.label(theme::body_text(
                    "Model identity will appear after the next predictive suggestion.",
                    13.0,
                    theme::INK_SECONDARY,
                ));
            } else {
                ui.label(theme::mono_text(
                    &self.predictive_model_metadata,
                    12.0,
                    theme::INK_PRIMARY,
                ));
            }
            if self
                .search_profile
                .finite_options(&self.predictive_solver)
                .is_none()
                && let Some(message) = predictive_reply_book_text(
                    self.observations.len(),
                    self.predictive_artifact_state,
                )
            {
                ui.add_space(6.0);
                ui.label(theme::body_text(message, 12.5, theme::INK_SECONDARY));
            }
        });
    }

    fn show_search_allocation_card(&self, ui: &mut egui::Ui) {
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::semibold_text(
                ui,
                "Search allocation",
                16.0,
                theme::INK_PRIMARY,
            ));
            ui.add_space(10.0);
            policy_row(ui, "Mode", self.config.search_policy_mode.label());
            policy_row(
                ui,
                "Exact search",
                &format!(
                    "<= {} survivors; exhaustive <= {}",
                    self.config.exact_threshold, self.config.exact_exhaustive_threshold
                ),
            );
            policy_row(
                ui,
                "Lookahead",
                &format!(
                    "<= {} survivors; medium profile <= {}",
                    self.config.lookahead_threshold, self.config.medium_state_lookahead_threshold
                ),
            );
            policy_row(
                ui,
                "Candidate pools",
                &format!(
                    "exact {} · lookahead {}/{}",
                    self.config.exact_candidate_pool,
                    self.config.lookahead_candidate_pool,
                    self.config.medium_state_lookahead_candidate_pool
                ),
            );
            policy_row(
                ui,
                "Danger escalation",
                &format!(
                    "lookahead {:.2} · exact {:.2}",
                    self.config.danger_lookahead_threshold, self.config.danger_exact_threshold
                ),
            );
        });
    }

    fn show_predictive_contract_card(&self, ui: &mut egui::Ui) {
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::semibold_text(
                ui,
                "Predictive contract",
                16.0,
                theme::INK_PRIMARY,
            ));
            ui.add_space(10.0);
            policy_row(
                ui,
                "Puzzle date",
                if self.date_text.is_empty() {
                    "not selected"
                } else {
                    &self.date_text
                },
            );
            policy_row(ui, "Profile", self.search_profile.label());
            policy_row(
                ui,
                "Artifact path",
                if self.predictive_execution.is_none() {
                    "Awaiting current search result"
                } else if self.predictive_execution.as_ref().is_some_and(|execution| {
                    execution.route == crate::predictive::PredictiveRegime::Finite
                }) {
                    predictive_finite_banner_text(self.search_profile)
                } else {
                    self.predictive_artifact_state.banner_text()
                },
            );
            if let Some(search) = &self.predictive_finite_search {
                policy_row(ui, "Finite search", &format_finite_search_summary(search));
            }
            policy_row(
                ui,
                "Recovery",
                self.predictive_recovery_mode
                    .map_or("not active", RecoveryMode::label),
            );
            policy_row(
                ui,
                "Manual overrides",
                &format!(
                    "{} auditable word weights",
                    self.config.manual_weights.len()
                ),
            );
            policy_row(ui, "Registry", &predictive_registry_summary(&self.config));
        });
    }
}
