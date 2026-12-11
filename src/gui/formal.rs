use super::*;

impl WordleGuiApp {
    pub(super) fn show_formal_panel(&mut self, ui: &mut egui::Ui) {
        if self.formal_solver.is_none() {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                let title = match self.formal_availability {
                    FormalAvailability::Loading => "Loading formal policy artifacts",
                    FormalAvailability::Unavailable(_) => "Formal policy artifacts unavailable",
                    _ => "Formal policy artifacts not built",
                };
                ui.label(theme::semibold_text(ui, title, 16.0, theme::INK_PRIMARY));
                ui.add_space(8.0);
                ui.label(theme::body_text(
                    FORMAL_UNAVAILABLE_TEXT,
                    13.5,
                    theme::INK_SECONDARY,
                ));
                match &self.formal_availability {
                    FormalAvailability::Loading => {
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(theme::body_text(
                                "Validating optional formal artifacts...",
                                13.0,
                                theme::INK_SECONDARY,
                            ));
                        });
                    }
                    FormalAvailability::Unavailable(error) => {
                        ui.add_space(6.0);
                        ui.label(theme::body_text(error, 13.0, theme::DANGER));
                    }
                    _ => {}
                }
                ui.add_space(8.0);
                ui.label(theme::body_text(
                    "Formal mode is deliberately secondary. Predictive play remains fully active without these artifacts.",
                    12.5,
                    theme::INK_SUBTLE,
                ));
            });
            return;
        }

        ui.horizontal_wrapped(|ui| {
            if theme::primary_button(
                ui,
                "Recompute from current history",
                true,
                egui::vec2(210.0, 34.0),
            )
            .clicked()
            {
                self.mode = GuiSolverMode::FormalOptimal;
                self.schedule_recompute();
            }
            theme::pill_badge(
                ui,
                &format!("{} observations applied", self.observations.len()),
                theme::SURFACE_MUTED,
                theme::INK_SECONDARY,
                None,
            );
        });
        ui.add_space(12.0);

        if let Some(explanation) = &self.formal_explanation {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(theme::semibold_text(
                    ui,
                    "Verified policy state",
                    16.0,
                    theme::INK_PRIMARY,
                ));
                ui.add_space(10.0);
                policy_row(ui, "Model", &explanation.model_id);
                policy_row(ui, "Manifest", &explanation.manifest_hash);
                policy_row(
                    ui,
                    "Objective",
                    &format!(
                        "worst {} · expected {:.6}",
                        explanation.objective.worst_case_depth,
                        explanation.objective.expected_guesses
                    ),
                );
                policy_row(
                    ui,
                    "Surviving answers",
                    &explanation.surviving_answers.to_string(),
                );

                if !explanation.tied_moves.is_empty() {
                    ui.add_space(10.0);
                    theme::subtle_divider(ui);
                    ui.add_space(10.0);
                    ui.label(theme::semibold_text(
                        ui,
                        "Tied optimal moves",
                        14.0,
                        theme::INK_PRIMARY,
                    ));
                    ui.add_space(6.0);
                    for suggestion in &explanation.tied_moves {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(theme::bold_text(
                                ui,
                                suggestion.word.to_ascii_uppercase(),
                                14.5,
                                theme::INK_PRIMARY,
                            ));
                            ui.label(theme::mono_text(
                                format!(
                                    "worst {} · expected {:.6}",
                                    suggestion.objective.worst_case_depth,
                                    suggestion.objective.expected_guesses
                                ),
                                12.5,
                                theme::INK_SECONDARY,
                            ));
                        });
                        ui.add_space(4.0);
                    }
                }
            });
        }

        if self.computing {
            ui.add_space(10.0);
            ui.spinner();
        } else if !self.status.message().is_empty() {
            ui.add_space(10.0);
            ui.label(theme::body_text(
                self.status.message(),
                13.0,
                self.status.color(),
            ));
        }
    }
}
