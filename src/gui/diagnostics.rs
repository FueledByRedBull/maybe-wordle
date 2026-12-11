use super::*;

impl WordleGuiApp {
    pub(super) fn show_diagnostics_panel(&mut self, ui: &mut egui::Ui) {
        let surface = gui_surface_state(
            self.computing,
            &self.status,
            self.predictive_recovery_mode,
            self.predictive_suggestions.len(),
        );
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(10.0, 8.0);
            diagnostic_badge(ui, "Surface state", surface.label());
            diagnostic_badge(
                ui,
                "Worker",
                if self.computing {
                    "running latest request"
                } else {
                    "idle"
                },
            );
            diagnostic_badge(
                ui,
                "Artifact",
                if self
                    .search_profile
                    .finite_options(&self.predictive_solver)
                    .is_some()
                {
                    predictive_finite_banner_text(self.search_profile)
                } else {
                    self.predictive_artifact_state.banner_text()
                },
            );
            diagnostic_badge(ui, "Survivors", &self.surviving_count.to_string());
        });

        if let Some(search) = &self.predictive_finite_search {
            ui.add_space(8.0);
            ui.label(theme::mono_text(
                format_finite_search_summary(search),
                12.0,
                theme::INK_SECONDARY,
            ));
        }

        ui.add_space(14.0);
        if is_compact_layout(ui.available_width()) {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.show_live_trace(ui);
            });
            ui.add_space(12.0);
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.show_recovery_provenance(ui);
            });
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
                        theme::card_frame().show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            self.show_live_trace(ui);
                        });
                    },
                );
                ui.allocate_ui_with_layout(
                    egui::vec2(col_w, 0.0),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.set_width(col_w);
                        theme::card_frame().show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            self.show_recovery_provenance(ui);
                        });
                    },
                );
            });
        }

        ui.add_space(14.0);
        ui.label(theme::body_text(
            "The cancellable solver worker shares one replaceable pending slot: obsolete queued work is discarded, and active searches stop when a newer generation arrives.",
            12.0,
            theme::INK_SUBTLE,
        ));
    }

    pub(super) fn show_live_trace(&self, ui: &mut egui::Ui) {
        ui.label(theme::semibold_text(
            ui,
            "Live trace",
            16.0,
            theme::INK_PRIMARY,
        ));
        ui.add_space(10.0);
        policy_row(ui, "Generation", &self.latest_generation.to_string());
        policy_row(
            ui,
            "Suggestions",
            &self.predictive_suggestions.len().to_string(),
        );
        policy_row(
            ui,
            "Candidates",
            &self.predictive_candidates.len().to_string(),
        );
        policy_row(ui, "Posterior mass", &format!("{:.6}", self.total_weight));
        if let Some(execution) = &self.predictive_execution {
            policy_row(ui, "Actual route", execution.route_label());
            policy_row(ui, "Objective", execution.objective.label());
            policy_row(ui, "Legal actions", execution.action_scope.label());
            policy_row(ui, "Root coverage", execution.candidate_scope.label());
            ui.add_space(6.0);
            ui.label(theme::mono_text(
                execution.summary(),
                11.5,
                theme::INK_SECONDARY,
            ));
        } else {
            policy_row(ui, "Actual route", "No current execution");
        }
    }

    pub(super) fn show_recovery_provenance(&self, ui: &mut egui::Ui) {
        ui.label(theme::semibold_text(
            ui,
            "Recovery & provenance",
            16.0,
            theme::INK_PRIMARY,
        ));
        ui.add_space(10.0);
        ui.label(theme::body_text(
            if self.status.message().is_empty() {
                "No runtime error."
            } else {
                self.status.message()
            },
            13.0,
            if self.status.is_error() {
                theme::DANGER
            } else {
                theme::INK_PRIMARY
            },
        ));
        ui.add_space(10.0);
        theme::subtle_divider(ui);
        ui.add_space(10.0);
        ui.label(theme::mono_text(
            if self.predictive_model_metadata.is_empty() {
                "No model response has been received yet."
            } else {
                &self.predictive_model_metadata
            },
            12.0,
            theme::INK_SECONDARY,
        ));
    }
}
