use super::*;

const BOARD_TILE_GAP: f32 = 6.0;

impl WordleGuiApp {
    pub(super) fn show_play(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.show_play_banners(ui);
        self.show_play_toolbar(ui);
        ui.add_space(12.0);

        let available_width = ui.available_width();
        if is_compact_layout(available_width) {
            self.show_board_card(ui, ctx, available_width);
            ui.add_space(14.0);
            self.show_companion_column(ui, available_width);
            return;
        }

        let gutter = 16.0;
        let board_width = (available_width * 0.34).clamp(328.0, 368.0);
        let right_width = (available_width - board_width - gutter).max(320.0);

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gutter;
            ui.allocate_ui_with_layout(
                egui::vec2(board_width, 0.0),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_width(board_width);
                    self.show_board_card(ui, ctx, board_width);
                },
            );
            ui.allocate_ui_with_layout(
                egui::vec2(right_width, 0.0),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_width(right_width);
                    self.show_companion_column(ui, right_width);
                },
            );
        });
    }

    fn show_play_banners(&mut self, ui: &mut egui::Ui) {
        let mut showed_any = false;

        if self.mode == GuiSolverMode::Predictive
            && let Some(notice) = self.history_coverage.notice()
        {
            theme::notice_banner_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(theme::body_text(notice, 12.5, theme::NOTICE_INK));
            });
            showed_any = true;
        }

        let show_status_banner = !self.status.message().is_empty()
            && !matches!(self.status, GuiStatus::Loading(_))
            && self.history_coverage.notice().as_deref() != Some(self.status.message());

        if show_status_banner || self.request_sender.is_none() {
            if showed_any {
                ui.add_space(8.0);
            }
            let is_error = self.status.is_error() || self.request_sender.is_none();
            theme::notice_banner_frame(is_error).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    let message = if !self.status.message().is_empty() {
                        self.status.message()
                    } else {
                        "Suggestion worker is offline."
                    };
                    ui.label(theme::body_text(
                        message,
                        13.0,
                        if is_error {
                            theme::DANGER
                        } else {
                            theme::NOTICE_INK
                        },
                    ));
                    if self.request_sender.is_none()
                        && theme::secondary_button(
                            ui,
                            "Retry worker",
                            true,
                            egui::vec2(100.0, 28.0),
                        )
                        .clicked()
                    {
                        self.retry_worker();
                    }
                });
            });
            showed_any = true;
        }

        if showed_any {
            ui.add_space(10.0);
        }
    }

    fn show_play_toolbar(&mut self, ui: &mut egui::Ui) {
        let formal_available = self.formal_solver.is_some();
        let has_custom_options = self.search_profile != GuiSearchProfile::Configured
            || self.force_in_two_only
            || self.top != 10;

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(10.0, 6.0);

            let previous_mode = self.mode;
            ui.label(theme::semibold_text(ui, "Mode", 12.5, theme::INK_SECONDARY));
            let tool = egui::ComboBox::from_id_salt("solver-mode")
                .width(116.0)
                .selected_text(self.mode.label(formal_available))
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut self.mode,
                        GuiSolverMode::Predictive,
                        GuiSolverMode::Predictive.label(formal_available),
                    );
                    ui.selectable_value(
                        &mut self.mode,
                        GuiSolverMode::Absurdle,
                        GuiSolverMode::Absurdle.label(formal_available),
                    );
                    if formal_available {
                        ui.selectable_value(
                            &mut self.mode,
                            GuiSolverMode::FormalOptimal,
                            GuiSolverMode::FormalOptimal.label(formal_available),
                        );
                    }
                })
                .response;
            name_combo_box(&tool, "Mode", self.mode.label(formal_available));
            if self.mode != previous_mode {
                self.schedule_recompute();
            }

            if self.mode == GuiSolverMode::Predictive {
                let date_label =
                    ui.label(theme::semibold_text(ui, "Date", 12.5, theme::INK_SECONDARY));
                let date_changed = ui
                    .add_sized(
                        [106.0, 28.0],
                        egui::TextEdit::singleline(&mut self.date_text)
                            .font(egui::TextStyle::Monospace)
                            .vertical_align(egui::Align::Center)
                            .margin(egui::Margin::symmetric(8, 4)),
                    )
                    .labelled_by(date_label.id)
                    .changed();
                if date_changed {
                    self.schedule_recompute();
                }

                if ui.checkbox(&mut self.hard_mode, "Hard mode").changed() {
                    self.schedule_recompute();
                }
            } else if self.mode == GuiSolverMode::FormalOptimal {
                let model_label = if let Some(explanation) = &self.formal_explanation {
                    format!("Model {}", explanation.model_id)
                } else {
                    format!("Model {}", DEFAULT_FORMAL_MODEL_ID)
                };
                theme::pill_badge(
                    ui,
                    &model_label,
                    theme::SURFACE_MUTED,
                    theme::INK_SECONDARY,
                    Some(theme::BORDER_SUBTLE),
                );
            }

            let options_label = if self.show_search_options {
                "Hide options"
            } else if has_custom_options {
                "Search options (custom)"
            } else {
                "Search options"
            };
            let options_btn = egui::Button::new(theme::semibold_text(
                ui,
                options_label,
                12.5,
                if has_custom_options || self.show_search_options {
                    theme::ACCENT_INK
                } else {
                    theme::INK_SECONDARY
                },
            ))
            .fill(if has_custom_options || self.show_search_options {
                theme::ACCENT_SOFT
            } else {
                theme::SURFACE_BG
            })
            .stroke(egui::Stroke::new(
                1.0,
                if has_custom_options || self.show_search_options {
                    theme::ACCENT_BORDER
                } else {
                    theme::BORDER_SUBTLE
                },
            ))
            .corner_radius(egui::CornerRadius::same(theme::CONTROL_RADIUS))
            .min_size(egui::vec2(0.0, 28.0));

            let options_resp = ui.add(options_btn);
            options_resp.widget_info(|| {
                egui::WidgetInfo::selected(
                    egui::WidgetType::Button,
                    true,
                    self.show_search_options,
                    options_label,
                )
            });
            if options_resp.clicked() {
                self.show_search_options = !self.show_search_options;
            }
        });

        if self.show_search_options {
            ui.add_space(8.0);
            egui::Frame::default()
                .fill(theme::SURFACE_BG)
                .stroke(egui::Stroke::new(1.0, theme::BORDER_SUBTLE))
                .corner_radius(egui::CornerRadius::same(theme::CONTROL_RADIUS + 2))
                .inner_margin(egui::Margin::symmetric(14, 10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(12.0, 6.0);
                        if self.mode == GuiSolverMode::Predictive {
                            let previous_profile = self.search_profile;
                            ui.label(theme::semibold_text(
                                ui,
                                "Profile",
                                12.5,
                                theme::INK_SECONDARY,
                            ));
                            let profile = egui::ComboBox::from_id_salt("predictive-search-profile")
                                .width(190.0)
                                .selected_text(self.search_profile.label())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.search_profile,
                                        GuiSearchProfile::Configured,
                                        GuiSearchProfile::Configured.label(),
                                    );
                                    ui.selectable_value(
                                        &mut self.search_profile,
                                        GuiSearchProfile::FiniteFast,
                                        GuiSearchProfile::FiniteFast.label(),
                                    );
                                    ui.selectable_value(
                                        &mut self.search_profile,
                                        GuiSearchProfile::FiniteStrong,
                                        GuiSearchProfile::FiniteStrong.label(),
                                    );
                                })
                                .response;
                            name_combo_box(&profile, "Profile", self.search_profile.label());
                            if self.search_profile != previous_profile {
                                self.schedule_recompute();
                            }

                            if ui
                                .checkbox(&mut self.force_in_two_only, "Force in 2 only")
                                .changed()
                            {
                                self.schedule_recompute();
                            }
                        }

                        // The count lives in the label so no unnamed value spinner is exposed.
                        let top_label = ui.label(theme::semibold_text(
                            ui,
                            format!("Top {} suggestions", self.top),
                            12.5,
                            theme::INK_SECONDARY,
                        ));
                        ui.spacing_mut().slider_width = 96.0;
                        if ui
                            .add(
                                egui::Slider::new(&mut self.top, 3..=20)
                                    .trailing_fill(true)
                                    .show_value(false),
                            )
                            .labelled_by(top_label.id)
                            .changed()
                        {
                            self.schedule_recompute();
                        }

                        if !formal_available {
                            ui.label(theme::body_text(
                                FORMAL_UNAVAILABLE_TEXT,
                                12.0,
                                theme::INK_SUBTLE,
                            ));
                        }
                    });
                });
        }
    }

    fn show_board_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, card_width: f32) {
        let game_status = game::status(&self.observations, self.rules()).ok();
        let game_active = matches!(game_status, Some(GameStatus::Active));

        theme::card_frame().show(ui, |ui| {
            let inner_width = (card_width - 36.0).max(240.0);
            ui.set_width(inner_width);

            ui.horizontal(|ui| {
                ui.label(theme::semibold_text(
                    ui,
                    "Game Board",
                    16.0,
                    theme::INK_PRIMARY,
                ));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (turn_label, badge_bg, badge_fg) = match game_status {
                        Some(GameStatus::Solved) => (
                            format!("Solved in {}", self.observations.len()),
                            theme::ACCENT_SOFT,
                            theme::ACCENT_INK,
                        ),
                        Some(GameStatus::Exhausted) => {
                            ("6 of 6 used".to_string(), theme::DANGER_BG, theme::DANGER)
                        }
                        _ if self.mode == GuiSolverMode::Absurdle => (
                            format!("{} rows", self.observations.len()),
                            theme::SURFACE_MUTED,
                            theme::INK_SECONDARY,
                        ),
                        _ => (
                            format!("Turn {} of 6", (self.observations.len() + 1).min(6)),
                            theme::SURFACE_MUTED,
                            theme::INK_SECONDARY,
                        ),
                    };
                    theme::pill_badge(ui, &turn_label, badge_bg, badge_fg, None);
                });
            });
            ui.add_space(12.0);

            let tile_size = ((inner_width - 4.0 * BOARD_TILE_GAP) / 5.0)
                .floor()
                .clamp(46.0, 54.0);
            let clicked_tile = show_interactive_game_board(
                ui,
                inner_width,
                tile_size,
                &self.observations,
                &self.current_guess,
                self.current_feedback,
                game_active,
            );
            if let Some(index) = clicked_tile {
                self.apply_board_action(BoardAction::CycleTile(index));
            }

            ui.add_space(6.0);
            ui.label(theme::body_text(
                "Click active-row tiles to cycle feedback (A absent · P present · C correct).",
                12.0,
                theme::INK_SUBTLE,
            ));

            ui.add_space(8.0);
            theme::subtle_divider(ui);
            ui.add_space(10.0);

            let mut keyboard_apply = false;
            let mut guess_id = None;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                let guess_label = ui.label(theme::semibold_text(
                    ui,
                    "Guess",
                    12.5,
                    theme::INK_SECONDARY,
                ));
                let response = ui
                    .add_sized(
                        [100.0, 30.0],
                        egui::TextEdit::singleline(&mut self.current_guess)
                            .hint_text("e.g. crane")
                            .vertical_align(egui::Align::Center)
                            .margin(egui::Margin::symmetric(8, 4)),
                    )
                    .labelled_by(guess_label.id);
                guess_id = Some(response.id);
                if response.changed() {
                    self.apply_board_action(BoardAction::ReplaceGuess(self.current_guess.clone()));
                }
                keyboard_apply |=
                    response.lost_focus() && ctx.input(|input| input.key_pressed(egui::Key::Enter));

                let feedback_label =
                    ui.label(theme::semibold_text(ui, "Code", 12.5, theme::INK_SECONDARY));
                let mut edited_feedback = self.feedback_code.clone();
                let feedback_response = ui
                    .add_sized(
                        [82.0, 30.0],
                        egui::TextEdit::singleline(&mut edited_feedback)
                            .font(egui::TextStyle::Monospace)
                            .hint_text("01210")
                            .vertical_align(egui::Align::Center)
                            .margin(egui::Margin::symmetric(8, 4)),
                    )
                    .labelled_by(feedback_label.id);
                if feedback_response.changed() {
                    self.update_feedback_code(edited_feedback);
                }
                keyboard_apply |= feedback_response.lost_focus()
                    && ctx.input(|input| input.key_pressed(egui::Key::Enter));
            });

            if keyboard_apply && self.can_apply_row() {
                self.commit_current_row();
                if let Some(guess_id) = guess_id {
                    ctx.memory_mut(|memory| memory.request_focus(guess_id));
                }
            }

            if let Err(error) = parse_feedback(&self.feedback_code) {
                ui.add_space(6.0);
                ui.label(theme::body_text(
                    format!("Feedback draft: {error}. Apply is disabled."),
                    12.0,
                    theme::DANGER,
                ));
            }

            ui.add_space(10.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                if theme::primary_button(
                    ui,
                    "Apply row",
                    self.can_apply_row(),
                    egui::vec2(106.0, 34.0),
                )
                .clicked()
                {
                    self.commit_current_row();
                }
                if theme::secondary_button(
                    ui,
                    "Undo",
                    !self.observations.is_empty(),
                    egui::vec2(68.0, 34.0),
                )
                .clicked()
                {
                    self.observations.pop();
                    self.schedule_recompute();
                }
                if theme::secondary_button(ui, "Reset", true, egui::vec2(68.0, 34.0)).clicked() {
                    self.reset_game();
                }
            });

            ui.add_space(8.0);
            ui.label(theme::body_text(
                "Type a 5-letter word, enter 0/1/2 (or b/y/g), press Enter. Ctrl+Z undoes.",
                11.5,
                theme::INK_SUBTLE,
            ));
        });
    }

    fn reset_game(&mut self) {
        self.observations.clear();
        self.apply_board_action(BoardAction::Reset);
        self.selected_suggestion = None;
        self.schedule_recompute();
    }

    pub(super) fn use_guess_word(&mut self, word: &str) {
        self.apply_board_action(BoardAction::ReplaceGuess(word.to_string()));
        self.selected_suggestion = Some(word.to_string());
    }

    fn show_companion_column(&mut self, ui: &mut egui::Ui, column_width: f32) {
        self.show_recommendations_card(ui, column_width);
        if self.mode == GuiSolverMode::Predictive {
            ui.add_space(12.0);
            self.show_candidates_card(ui, column_width);
        }
    }

    fn show_recommendations_card(&mut self, ui: &mut egui::Ui, column_width: f32) {
        let game_status = game::status(&self.observations, self.rules()).ok();
        let game_active = matches!(game_status, Some(GameStatus::Active));

        theme::hero_card_frame().show(ui, |ui| {
            let inner_width = (column_width - 36.0).max(260.0);
            ui.set_width(inner_width);

            let heading = match self.mode {
                GuiSolverMode::Predictive => "Wordle Suggestions",
                GuiSolverMode::Absurdle => "Absurdle Suggestions",
                GuiSolverMode::FormalOptimal => "Formal Suggestions",
            };

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                ui.label(theme::semibold_text(ui, heading, 16.0, theme::INK_PRIMARY));

                let count_text = if self.computing {
                    "Updating".to_string()
                } else if !game_active {
                    match game_status {
                        Some(GameStatus::Solved) => {
                            format!("Solved in {}", self.observations.len())
                        }
                        Some(GameStatus::Exhausted) => "6 turns used".to_string(),
                        _ => "Complete".to_string(),
                    }
                } else if self.surviving_count == 1 {
                    "1 possible answer".to_string()
                } else {
                    format!("{} possible answers", self.surviving_count)
                };
                theme::pill_badge(
                    ui,
                    &count_text,
                    if self.surviving_count == 1 && game_active && !self.computing {
                        theme::ACCENT_SOFT
                    } else {
                        theme::SURFACE_MUTED
                    },
                    if self.surviving_count == 1 && game_active && !self.computing {
                        theme::ACCENT_INK
                    } else {
                        theme::INK_PRIMARY
                    },
                    None,
                );

                if let Some(mode) = self.predictive_recovery_mode {
                    theme::pill_badge(
                        ui,
                        &format!("Recovery: {}", mode.label()),
                        theme::NOTICE_BG,
                        theme::NOTICE_INK,
                        Some(theme::NOTICE_BORDER),
                    );
                }

                if let Some(route_badge) = self.short_route_badge() {
                    theme::pill_badge(
                        ui,
                        route_badge,
                        theme::SURFACE_BG,
                        theme::INK_SECONDARY,
                        Some(theme::BORDER_SUBTLE),
                    );
                }
            });

            ui.add_space(10.0);

            if self.computing {
                ui.horizontal(|ui| {
                    ui.spinner();
                    let loading_copy = if self.status.message().is_empty() {
                        "Computing recommendations..."
                    } else {
                        self.status.message()
                    };
                    ui.label(theme::body_text(loading_copy, 13.5, theme::INK_SECONDARY));
                });
                return;
            }

            if !game_active {
                ui.horizontal_wrapped(|ui| {
                    let turns = self.observations.len();
                    let headline = match game_status {
                        Some(GameStatus::Solved) => {
                            format!(
                                "Solved in {turns} turn{}.",
                                if turns == 1 { "" } else { "s" }
                            )
                        }
                        Some(GameStatus::Exhausted) => {
                            "All 6 turns used. Undo the last row or start a fresh game.".to_string()
                        }
                        _ => "Game complete.".to_string(),
                    };
                    ui.label(theme::semibold_text(ui, headline, 15.0, theme::INK_PRIMARY));
                    ui.add_space(8.0);
                    if theme::primary_button(ui, "New game", true, egui::vec2(96.0, 32.0)).clicked()
                    {
                        self.reset_game();
                    }
                });
                return;
            }

            self.show_hero_pick_section(ui);
            ui.add_space(10.0);
            theme::subtle_divider(ui);
            ui.add_space(10.0);
            self.show_suggestions_list_section(ui, inner_width);
        });
    }

    fn show_hero_pick_section(&mut self, ui: &mut egui::Ui) {
        match self.mode {
            GuiSolverMode::Predictive => {
                let Some(top) = self.predictive_suggestions.first().cloned() else {
                    let empty_copy = if self.status.is_error() {
                        "Could not rank moves for the current state. Check the date or undo the last row."
                    } else if self.force_in_two_only {
                        "No move guarantees a finish in two turns from here. Turn off Force in 2 only in Search options."
                    } else {
                        "No suggestions match the current filters."
                    };
                    ui.label(theme::body_text(empty_copy, 13.5, theme::INK_SECONDARY));
                    return;
                };

                let mut fill_word = None;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(10.0, 6.0);
                    ui.label(theme::bold_text(
                        ui,
                        top.word.to_ascii_uppercase(),
                        26.0,
                        theme::INK_PRIMARY,
                    ));
                    let tag = if top.solve_probability >= 0.999 {
                        "Guaranteed solve"
                    } else if top.force_in_two {
                        "Forces win in 2"
                    } else {
                        "Top pick"
                    };
                    theme::pill_badge(
                        ui,
                        tag,
                        theme::ACCENT_SOFT,
                        theme::ACCENT_INK,
                        Some(theme::ACCENT_BORDER),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::primary_button(ui, "Use guess", true, egui::vec2(104.0, 34.0))
                            .clicked()
                        {
                            fill_word = Some(top.word.clone());
                        }
                    });
                });

                ui.add_space(4.0);
                let explanation = plain_english_predictive_summary(&top, self.surviving_count);
                ui.label(theme::body_text(explanation, 13.0, theme::INK_SECONDARY));

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                    if let Some(value) = &top.finite_value {
                        theme::metric_chip(ui, "6-turn fail", &format_finite_failure_risk(value));
                        theme::metric_chip(
                            ui,
                            "Est. turns",
                            &format_finite_expected_attempts(value),
                        );
                        theme::metric_chip(
                            ui,
                            "Worst split",
                            &top.worst_non_green_bucket_size.to_string(),
                        );
                    } else {
                        let cost = format_suggestion_cost(&top);
                        if cost != "-" {
                            theme::metric_chip(ui, "Est. turns", &cost);
                        }
                        if top.solve_probability > 0.0005 {
                            theme::metric_chip(
                                ui,
                                "Solve now",
                                &format!("{:.1}%", top.solve_probability * 100.0),
                            );
                        }
                        theme::metric_chip(ui, "Info gain", &format!("{:.2} bits", top.entropy));
                        theme::metric_chip(
                            ui,
                            "Worst split",
                            &top.worst_non_green_bucket_size.to_string(),
                        );
                    }
                });

                if let Some(word) = fill_word {
                    self.use_guess_word(&word);
                }
            }
            GuiSolverMode::Absurdle => {
                let Some(top) = self.absurdle_suggestions.first().cloned() else {
                    ui.label(theme::body_text(
                        "No Absurdle suggestions available.",
                        13.5,
                        theme::INK_SECONDARY,
                    ));
                    return;
                };
                let mut fill_word = None;
                ui.horizontal_wrapped(|ui| {
                    ui.label(theme::bold_text(
                        ui,
                        top.word.to_ascii_uppercase(),
                        26.0,
                        theme::INK_PRIMARY,
                    ));
                    theme::pill_badge(
                        ui,
                        "Minimax best",
                        theme::ACCENT_SOFT,
                        theme::ACCENT_INK,
                        Some(theme::ACCENT_BORDER),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::primary_button(ui, "Use guess", true, egui::vec2(104.0, 34.0))
                            .clicked()
                        {
                            fill_word = Some(top.word.clone());
                        }
                    });
                });
                ui.add_space(4.0);
                ui.label(theme::body_text(
                    format!(
                        "Caps the adversary's largest bucket at {} answers (next largest {}).",
                        top.largest_bucket_size, top.second_largest_bucket_size
                    ),
                    13.0,
                    theme::INK_SECONDARY,
                ));
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    theme::metric_chip(ui, "Worst bucket", &top.largest_bucket_size.to_string());
                    theme::metric_chip(ui, "Second", &top.second_largest_bucket_size.to_string());
                    theme::metric_chip(ui, "Entropy", &format!("{:.2} bits", top.entropy));
                });
                if let Some(word) = fill_word {
                    self.use_guess_word(&word);
                }
            }
            GuiSolverMode::FormalOptimal => {
                let Some(explanation) = self.formal_explanation.clone() else {
                    ui.label(theme::body_text(
                        "No formal policy state available.",
                        13.5,
                        theme::INK_SECONDARY,
                    ));
                    return;
                };
                let Some(top) = explanation.tied_moves.first() else {
                    ui.label(theme::body_text(
                        "No verified formal moves for this state.",
                        13.5,
                        theme::INK_SECONDARY,
                    ));
                    return;
                };
                let mut fill_word = None;
                ui.horizontal_wrapped(|ui| {
                    ui.label(theme::bold_text(
                        ui,
                        top.word.to_ascii_uppercase(),
                        26.0,
                        theme::INK_PRIMARY,
                    ));
                    theme::pill_badge(
                        ui,
                        "Verified optimal",
                        theme::ACCENT_SOFT,
                        theme::ACCENT_INK,
                        Some(theme::ACCENT_BORDER),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::primary_button(ui, "Use guess", true, egui::vec2(104.0, 34.0))
                            .clicked()
                        {
                            fill_word = Some(top.word.clone());
                        }
                    });
                });
                ui.add_space(4.0);
                ui.label(theme::body_text(
                    format!(
                        "Verified under fixed model {}: worst case {} turns, {:.4} expected guesses.",
                        explanation.model_id,
                        top.objective.worst_case_depth,
                        top.objective.expected_guesses
                    ),
                    13.0,
                    theme::INK_SECONDARY,
                ));
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    theme::metric_chip(
                        ui,
                        "Worst depth",
                        &top.objective.worst_case_depth.to_string(),
                    );
                    theme::metric_chip(
                        ui,
                        "Expected",
                        &format!("{:.4}", top.objective.expected_guesses),
                    );
                    theme::metric_chip(ui, "Tied moves", &explanation.tied_moves.len().to_string());
                });
                if let Some(word) = fill_word {
                    self.use_guess_word(&word);
                }
            }
        }
    }

    fn short_route_badge(&self) -> Option<&'static str> {
        match self.mode {
            GuiSolverMode::Absurdle => Some("Absurdle minimax"),
            GuiSolverMode::FormalOptimal => Some("Formal verified"),
            GuiSolverMode::Predictive => {
                let execution = self.predictive_execution.as_ref()?;
                Some(match execution.route {
                    crate::predictive::PredictiveRegime::Finite => "Bounded finite",
                    crate::predictive::PredictiveRegime::Exact
                    | crate::predictive::PredictiveRegime::EscalatedExact => "Exact search",
                    crate::predictive::PredictiveRegime::Lookahead => "2-ply lookahead",
                    crate::predictive::PredictiveRegime::Proxy => "Live proxy",
                    crate::predictive::PredictiveRegime::Terminal => "Terminal turn",
                })
            }
        }
    }

    fn show_suggestions_list_section(&mut self, ui: &mut egui::Ui, inner_width: f32) {
        let subtitle = match self.mode {
            GuiSolverMode::Predictive => {
                if self
                    .search_profile
                    .finite_options(&self.predictive_solver)
                    .is_some()
                {
                    "Ranked alternatives by 6-turn failure risk, then expected attempts."
                } else {
                    "Click a word to inspect its evidence, or Use to load it onto the board."
                }
            }
            GuiSolverMode::Absurdle => "Ranked moves minimizing the largest surviving bucket.",
            GuiSolverMode::FormalOptimal => "Tied optimal moves under the verified fixed model.",
        };
        ui.label(theme::body_text(subtitle, 12.0, theme::INK_SUBTLE));
        ui.add_space(8.0);

        match self.mode {
            GuiSolverMode::Predictive => {
                if self.predictive_suggestions.is_empty() {
                    ui.label(theme::body_text(
                        "No suggestions match the current filters.",
                        13.0,
                        theme::INK_SECONDARY,
                    ));
                } else {
                    let finite_table = self
                        .search_profile
                        .finite_options(&self.predictive_solver)
                        .is_some();
                    let sorted_indices = sorted_predictive_indices(
                        &self.predictive_suggestions,
                        self.suggestion_sort,
                        self.suggestion_sort_descending,
                    );
                    let compact_table = inner_width < 470.0;
                    let show_info_bar = !finite_table && inner_width >= 580.0;
                    let max_entropy = self
                        .predictive_suggestions
                        .iter()
                        .map(|item| item.entropy)
                        .fold(0.0_f64, f64::max)
                        .max(1e-6);
                    let mut fill_word = None;
                    let visible_rows = sorted_indices.len().min(10) as f32;
                    let desired_table_height = (visible_rows * 29.0 + 34.0).clamp(92.0, 336.0);

                    egui::ScrollArea::vertical()
                        .id_salt("predictive-suggestion-scroll")
                        .min_scrolled_height(desired_table_height)
                        .max_height(336.0)
                        .show(ui, |ui| {
                            ui.set_min_width(inner_width);
                            egui::Grid::new("predictive-suggestion-table")
                                .striped(true)
                                .spacing(egui::vec2(if compact_table { 10.0 } else { 18.0 }, 4.5))
                                .min_col_width(28.0)
                                .show(ui, |ui| {
                                    if sort_header_button(
                                        ui,
                                        &self.sort_label("#", SuggestionSort::Rank),
                                        self.suggestion_sort == SuggestionSort::Rank,
                                    )
                                    .clicked()
                                    {
                                        self.toggle_suggestion_sort(SuggestionSort::Rank);
                                    }
                                    ui.label(theme::semibold_text(
                                        ui,
                                        "Word",
                                        12.0,
                                        theme::INK_SUBTLE,
                                    ));
                                    if finite_table {
                                        ui.label(theme::semibold_text(
                                            ui,
                                            "Quality",
                                            12.0,
                                            theme::INK_SUBTLE,
                                        ));
                                        ui.label(theme::semibold_text(
                                            ui,
                                            "Fail risk",
                                            12.0,
                                            theme::INK_SUBTLE,
                                        ));
                                        ui.label(theme::semibold_text(
                                            ui,
                                            "Est. turns",
                                            12.0,
                                            theme::INK_SUBTLE,
                                        ));
                                    } else {
                                        if sort_header_button(
                                            ui,
                                            &self.sort_label(
                                                "Solve",
                                                SuggestionSort::SolveProbability,
                                            ),
                                            self.suggestion_sort
                                                == SuggestionSort::SolveProbability,
                                        )
                                        .clicked()
                                        {
                                            self.toggle_suggestion_sort(
                                                SuggestionSort::SolveProbability,
                                            );
                                        }
                                        if sort_header_button(
                                            ui,
                                            &self.sort_label("Info", SuggestionSort::Entropy),
                                            self.suggestion_sort == SuggestionSort::Entropy,
                                        )
                                        .clicked()
                                        {
                                            self.toggle_suggestion_sort(SuggestionSort::Entropy);
                                        }
                                        if show_info_bar {
                                            ui.label(theme::semibold_text(
                                                ui,
                                                "Split",
                                                12.0,
                                                theme::INK_SUBTLE,
                                            ));
                                        }
                                        if !compact_table
                                            && sort_header_button(
                                                ui,
                                                &self.sort_label(
                                                    "Left",
                                                    SuggestionSort::ExpectedRemaining,
                                                ),
                                                self.suggestion_sort
                                                    == SuggestionSort::ExpectedRemaining,
                                            )
                                            .clicked()
                                        {
                                            self.toggle_suggestion_sort(
                                                SuggestionSort::ExpectedRemaining,
                                            );
                                        }
                                    }
                                    if !compact_table
                                        && sort_header_button(
                                            ui,
                                            &self.sort_label("Worst", SuggestionSort::WorstBucket),
                                            self.suggestion_sort == SuggestionSort::WorstBucket,
                                        )
                                        .clicked()
                                    {
                                        self.toggle_suggestion_sort(SuggestionSort::WorstBucket);
                                    }
                                    if !finite_table {
                                        ui.label(theme::semibold_text(
                                            ui,
                                            "Est.",
                                            12.0,
                                            theme::INK_SUBTLE,
                                        ));
                                    }
                                    ui.label("");
                                    ui.end_row();

                                    for index in sorted_indices {
                                        let suggestion = &self.predictive_suggestions[index];
                                        let selected = self.selected_suggestion.as_deref()
                                            == Some(suggestion.word.as_str());
                                        ui.label(theme::mono_text(
                                            (index + 1).to_string(),
                                            12.0,
                                            theme::INK_SUBTLE,
                                        ));
                                        let word_btn = egui::Button::new(theme::bold_text(
                                            ui,
                                            suggestion.word.to_ascii_uppercase(),
                                            13.5,
                                            if selected {
                                                theme::ACCENT_INK
                                            } else {
                                                theme::INK_PRIMARY
                                            },
                                        ))
                                        .fill(if selected {
                                            theme::ACCENT_SOFT
                                        } else {
                                            Color32::TRANSPARENT
                                        })
                                        .stroke(if selected {
                                            egui::Stroke::new(1.0, theme::ACCENT_BORDER)
                                        } else {
                                            egui::Stroke::NONE
                                        })
                                        .corner_radius(egui::CornerRadius::same(4))
                                        .min_size(egui::vec2(0.0, 24.0));
                                        if ui.add(word_btn).clicked() {
                                            self.selected_suggestion =
                                                Some(suggestion.word.clone());
                                            self.show_move_inspector = true;
                                        }

                                        if finite_table {
                                            if let Some(value) = &suggestion.finite_value {
                                                ui.label(theme::body_text(
                                                    short_finite_quality(value.quality),
                                                    12.0,
                                                    theme::INK_SECONDARY,
                                                ));
                                                ui.label(theme::mono_text(
                                                    format_finite_failure_risk(value),
                                                    12.5,
                                                    theme::INK_PRIMARY,
                                                ));
                                                ui.label(theme::mono_text(
                                                    format_finite_expected_attempts(value),
                                                    12.5,
                                                    theme::INK_PRIMARY,
                                                ));
                                            } else {
                                                ui.label(theme::body_text(
                                                    "pending",
                                                    12.0,
                                                    theme::INK_SUBTLE,
                                                ));
                                                ui.label(theme::mono_text(
                                                    "pending",
                                                    12.5,
                                                    theme::INK_SUBTLE,
                                                ));
                                                ui.label(theme::mono_text(
                                                    "-",
                                                    12.5,
                                                    theme::INK_SUBTLE,
                                                ));
                                            }
                                        } else {
                                            ui.label(theme::mono_text(
                                                format!(
                                                    "{:.1}%",
                                                    suggestion.solve_probability * 100.0
                                                ),
                                                12.5,
                                                if suggestion.solve_probability > 0.0005 {
                                                    theme::ACCENT_INK
                                                } else {
                                                    theme::INK_SUBTLE
                                                },
                                            ));
                                            ui.label(theme::mono_text(
                                                format!("{:.2}", suggestion.entropy),
                                                12.5,
                                                theme::INK_PRIMARY,
                                            ));
                                            if show_info_bar {
                                                theme::paint_inline_bar(
                                                    ui,
                                                    76.0,
                                                    (suggestion.entropy / max_entropy) as f32,
                                                    if index == 0 {
                                                        theme::ACCENT
                                                    } else {
                                                        theme::TILE_CORRECT_BG
                                                    },
                                                );
                                            }
                                            if !compact_table {
                                                ui.label(theme::mono_text(
                                                    format!("{:.2}", suggestion.expected_remaining),
                                                    12.5,
                                                    theme::INK_SECONDARY,
                                                ));
                                            }
                                        }

                                        if !compact_table {
                                            ui.label(theme::mono_text(
                                                suggestion.worst_non_green_bucket_size.to_string(),
                                                12.5,
                                                theme::INK_SECONDARY,
                                            ));
                                        }

                                        if !finite_table {
                                            ui.label(theme::mono_text(
                                                format_suggestion_cost(suggestion),
                                                12.5,
                                                theme::INK_PRIMARY,
                                            ));
                                        }

                                        let use_btn = egui::Button::new(theme::semibold_text(
                                            ui,
                                            "Use",
                                            12.0,
                                            theme::ACCENT_INK,
                                        ))
                                        .fill(theme::ACCENT_SOFT)
                                        .stroke(egui::Stroke::new(1.0, theme::ACCENT_BORDER))
                                        .corner_radius(egui::CornerRadius::same(4))
                                        .min_size(egui::vec2(42.0, 24.0));
                                        if ui.add(use_btn).clicked() {
                                            fill_word = Some(suggestion.word.clone());
                                        }
                                        ui.end_row();
                                    }
                                });
                        });

                    if let Some(word) = fill_word {
                        self.use_guess_word(&word);
                    }

                    ui.add_space(10.0);
                    theme::subtle_divider(ui);
                    ui.add_space(8.0);

                    let toggle_label = if self.show_move_inspector {
                        "Hide move details & evidence"
                    } else {
                        "Show move details & evidence"
                    };
                    let inspector_btn = ui.add(
                        egui::Button::new(theme::semibold_text(
                            ui,
                            toggle_label,
                            12.5,
                            theme::INK_SECONDARY,
                        ))
                        .fill(Color32::TRANSPARENT)
                        .stroke(egui::Stroke::NONE)
                        .min_size(egui::vec2(0.0, 26.0)),
                    );
                    inspector_btn.widget_info(|| {
                        egui::WidgetInfo::selected(
                            egui::WidgetType::Button,
                            true,
                            self.show_move_inspector,
                            toggle_label,
                        )
                    });
                    if inspector_btn.clicked() {
                        self.show_move_inspector = !self.show_move_inspector;
                    }

                    if self.show_move_inspector {
                        ui.add_space(6.0);
                        let inspected = self
                            .selected_suggestion
                            .as_deref()
                            .and_then(|word| {
                                self.predictive_suggestions
                                    .iter()
                                    .find(|suggestion| suggestion.word == word)
                            })
                            .or_else(|| self.predictive_suggestions.first());
                        show_suggestion_inspector(
                            ui,
                            inspected,
                            self.predictive_artifact_state,
                            self.predictive_recovery_mode,
                            self.predictive_execution.as_ref(),
                        );
                    }
                }
            }
            GuiSolverMode::Absurdle => {
                let mut fill_word = None;
                for (index, suggestion) in self.absurdle_suggestions.iter().enumerate() {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(theme::mono_text(
                            format!("{}.", index + 1),
                            12.0,
                            theme::INK_SUBTLE,
                        ));
                        ui.label(theme::bold_text(
                            ui,
                            suggestion.word.to_ascii_uppercase(),
                            14.5,
                            theme::INK_PRIMARY,
                        ));
                        ui.label(theme::mono_text(
                            format!(
                                "worst {} · 2nd {} · multi {} · H {:.3}",
                                suggestion.largest_bucket_size,
                                suggestion.second_largest_bucket_size,
                                suggestion.multi_answer_bucket_count,
                                suggestion.entropy
                            ),
                            12.0,
                            theme::INK_SECONDARY,
                        ));
                        let use_btn = egui::Button::new(theme::semibold_text(
                            ui,
                            "Use",
                            12.0,
                            theme::ACCENT_INK,
                        ))
                        .fill(theme::ACCENT_SOFT)
                        .stroke(egui::Stroke::new(1.0, theme::ACCENT_BORDER))
                        .corner_radius(egui::CornerRadius::same(4))
                        .min_size(egui::vec2(42.0, 24.0));
                        if ui.add(use_btn).clicked() {
                            fill_word = Some(suggestion.word.clone());
                        }
                    });
                    if index + 1 < self.absurdle_suggestions.len() {
                        ui.add_space(4.0);
                        theme::subtle_divider(ui);
                        ui.add_space(4.0);
                    }
                }
                if let Some(word) = fill_word {
                    self.use_guess_word(&word);
                }
            }
            GuiSolverMode::FormalOptimal => {
                let moves: Vec<_> = self
                    .formal_explanation
                    .iter()
                    .flat_map(|explanation| explanation.tied_moves.iter())
                    .cloned()
                    .collect();
                let mut fill_word = None;
                for (index, suggestion) in moves.iter().enumerate() {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(theme::bold_text(
                            ui,
                            suggestion.word.to_ascii_uppercase(),
                            14.5,
                            theme::INK_PRIMARY,
                        ));
                        ui.label(theme::mono_text(
                            format!(
                                "worst {} · expected {:.6} · buckets {}",
                                suggestion.objective.worst_case_depth,
                                suggestion.objective.expected_guesses,
                                join_bucket_sizes(&suggestion.bucket_sizes)
                            ),
                            12.0,
                            theme::INK_SECONDARY,
                        ));
                        let use_btn = egui::Button::new(theme::semibold_text(
                            ui,
                            "Use",
                            12.0,
                            theme::ACCENT_INK,
                        ))
                        .fill(theme::ACCENT_SOFT)
                        .stroke(egui::Stroke::new(1.0, theme::ACCENT_BORDER))
                        .corner_radius(egui::CornerRadius::same(4))
                        .min_size(egui::vec2(42.0, 24.0));
                        if ui.add(use_btn).clicked() {
                            fill_word = Some(suggestion.word.clone());
                        }
                    });
                    if index + 1 < moves.len() {
                        ui.add_space(4.0);
                        theme::subtle_divider(ui);
                        ui.add_space(4.0);
                    }
                }
                if let Some(word) = fill_word {
                    self.use_guess_word(&word);
                }
            }
        }
    }

    fn show_candidates_card(&mut self, ui: &mut egui::Ui, column_width: f32) {
        theme::card_frame().show(ui, |ui| {
            let inner_width = (column_width - 36.0).max(260.0);
            ui.set_width(inner_width);

            ui.horizontal(|ui| {
                ui.label(theme::semibold_text(
                    ui,
                    format!(
                        "Surviving candidates ({})",
                        self.predictive_candidates.len()
                    ),
                    15.0,
                    theme::INK_PRIMARY,
                ));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let toggle_text = if self.show_candidates {
                        "Hide"
                    } else {
                        "Browse"
                    };
                    if theme::secondary_button(ui, toggle_text, true, egui::vec2(72.0, 28.0))
                        .clicked()
                    {
                        self.show_candidates = !self.show_candidates;
                    }
                });
            });

            if self.show_candidates {
                ui.add_space(10.0);
                theme::subtle_divider(ui);
                ui.add_space(10.0);
                show_candidate_browser(ui, &mut self.candidate_filter, &self.predictive_candidates);
            }
        });
    }
}

fn sort_header_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    ui.add(
        egui::Button::new(theme::semibold_text(
            ui,
            label,
            12.0,
            if active {
                theme::ACCENT_INK
            } else {
                theme::INK_SUBTLE
            },
        ))
        .fill(if active {
            theme::ACCENT_SOFT
        } else {
            Color32::TRANSPARENT
        })
        .stroke(egui::Stroke::NONE)
        .corner_radius(egui::CornerRadius::same(4))
        .min_size(egui::vec2(28.0, 24.0)),
    )
}

fn short_finite_quality(quality: FiniteSearchQuality) -> &'static str {
    match quality {
        FiniteSearchQuality::Heuristic => "pending",
        FiniteSearchQuality::UpperBound => "rollout",
        FiniteSearchQuality::Exact => "exact",
    }
}

pub(super) fn plain_english_predictive_summary(
    suggestion: &Suggestion,
    surviving_count: usize,
) -> String {
    if suggestion.solve_probability >= 0.999 {
        return format!(
            "{} solves all modeled remaining answers — play it to finish.",
            suggestion.word.to_ascii_uppercase()
        );
    }
    if let Some(value) = &suggestion.finite_value {
        return format!(
            "{} ({}) with {} modeled 6-turn failure risk and {} expected remaining turns (worst split {}).",
            suggestion.word.to_ascii_uppercase(),
            finite_quality_label(value.quality),
            format_finite_failure_risk(value),
            format_finite_expected_attempts(value),
            suggestion.worst_non_green_bucket_size,
        );
    }
    let solve_pct = suggestion.solve_probability * 100.0;
    let lead = if suggestion.force_in_two {
        "Guarantees a finish within 2 more turns".to_string()
    } else if solve_pct >= 1.0 {
        format!("{solve_pct:.1}% chance to solve on this turn")
    } else {
        "Pure information split".to_string()
    };
    let cost_suffix = format_suggestion_cost(suggestion);
    if cost_suffix != "-" {
        format!(
            "{lead} · est. {cost_suffix} turns remaining · narrows {surviving_count} answers to ~{:.1} on average (worst group {}).",
            suggestion.expected_remaining, suggestion.worst_non_green_bucket_size
        )
    } else {
        format!(
            "{lead} · narrows {surviving_count} answers to ~{:.1} on average (worst group {}).",
            suggestion.expected_remaining, suggestion.worst_non_green_bucket_size
        )
    }
}

/// egui leaves a combo box without a trailing label unnamed; name it directly and expose the
/// selection as its value.
fn name_combo_box(response: &egui::Response, name: &str, selected: &str) {
    response.widget_info(|| {
        let mut info = egui::WidgetInfo::labeled(egui::WidgetType::ComboBox, true, name);
        info.current_text_value = Some(selected.to_string());
        info
    });
}

pub(super) fn show_suggestion_inspector(
    ui: &mut egui::Ui,
    suggestion: Option<&Suggestion>,
    artifact_state: PredictiveArtifactState,
    recovery_mode: Option<RecoveryMode>,
    execution: Option<&SearchExecution>,
) {
    let Some(suggestion) = suggestion else {
        ui.label(theme::body_text(
            "Select a suggestion row to inspect its evidence.",
            13.0,
            theme::INK_SECONDARY,
        ));
        return;
    };
    ui.horizontal_wrapped(|ui| {
        ui.label(theme::bold_text(
            ui,
            suggestion.word.to_ascii_uppercase(),
            17.0,
            theme::INK_PRIMARY,
        ));
        theme::pill_badge(
            ui,
            suggestion.value_kind.label(),
            theme::SURFACE_MUTED,
            theme::INK_SECONDARY,
            None,
        );
        if suggestion.force_in_two {
            theme::pill_badge(
                ui,
                "Force in 2",
                theme::ACCENT_SOFT,
                theme::ACCENT_INK,
                Some(theme::ACCENT_BORDER),
            );
        }
    });
    ui.add_space(4.0);
    if let Some(value) = &suggestion.finite_value {
        ui.label(theme::body_text(
            format!(
                "{} · failure risk {} · expected remaining attempts {}",
                finite_quality_label(value.quality),
                format_finite_failure_risk(value),
                format_finite_expected_attempts(value),
            ),
            12.5,
            theme::INK_PRIMARY,
        ));
        if value.quality == FiniteSearchQuality::UpperBound {
            ui.label(theme::body_text(
                "Completed rollout: the combined lexicographic objective is bounded, while these two displayed scalars are rollout values rather than individual bounds.",
                12.0,
                theme::INK_SECONDARY,
            ));
        }
    } else {
        ui.label(theme::body_text(
            format!(
                "Solve probability {:.4} · entropy {:.4} bits · expected remaining {:.2}",
                suggestion.solve_probability, suggestion.entropy, suggestion.expected_remaining
            ),
            12.5,
            theme::INK_PRIMARY,
        ));
    }
    ui.label(theme::body_text(
        format!(
            "Worst non-green bucket: {} answers ({:.1}% posterior mass) · {} large buckets · {} dangerous-mass buckets.",
            suggestion.worst_non_green_bucket_size,
            suggestion.largest_non_green_bucket_mass * 100.0,
            suggestion.large_non_green_bucket_count,
            suggestion.dangerous_mass_bucket_count
        ),
        12.5,
        theme::INK_SECONDARY,
    ));
    ui.label(theme::body_text(
        format!(
            "Artifact source: {}. Recovery: {}.",
            if matches!(suggestion.value_kind, SuggestionValueKind::Finite(_)) {
                "bounded finite search (predictive books not used)"
            } else {
                artifact_state.banner_text()
            },
            recovery_mode.map_or("not active", RecoveryMode::label)
        ),
        12.0,
        theme::INK_SUBTLE,
    ));
    if let Some(execution) = execution {
        ui.add_space(2.0);
        ui.label(theme::mono_text(
            execution.summary(),
            11.5,
            theme::INK_SUBTLE,
        ));
    }
}

pub(super) fn matching_candidates<'a>(
    candidates: &'a [PredictiveCandidateSummary],
    filter: &str,
) -> Vec<&'a PredictiveCandidateSummary> {
    let normalized = filter.trim().to_ascii_lowercase();
    candidates
        .iter()
        .filter(|candidate| candidate.word.contains(&normalized))
        .collect()
}

pub(super) fn candidate_csv(candidates: &[&PredictiveCandidateSummary]) -> String {
    let mut csv = String::from("word,probability,modeled_weight,fallback_support\n");
    for candidate in candidates {
        csv.push_str(&format!(
            "{},{:.12},{:.12},{}\n",
            candidate.word,
            candidate.probability,
            candidate.modeled_weight,
            candidate.fallback_support
        ));
    }
    csv
}

pub(super) fn show_candidate_browser(
    ui: &mut egui::Ui,
    filter: &mut String,
    candidates: &[PredictiveCandidateSummary],
) -> egui::scroll_area::ScrollAreaOutput<()> {
    let mut copy = false;
    let mut filter_changed = false;
    ui.horizontal_wrapped(|ui| {
        let filter_label = ui.label(theme::semibold_text(
            ui,
            "Filter",
            12.5,
            theme::INK_SECONDARY,
        ));
        filter_changed = ui
            .add_sized(
                [180.0, 28.0],
                egui::TextEdit::singleline(filter)
                    .hint_text("Filter answers")
                    .vertical_align(egui::Align::Center)
                    .margin(egui::Margin::symmetric(8, 4)),
            )
            .labelled_by(filter_label.id)
            .changed();
        copy = theme::secondary_button(ui, "Copy CSV", true, egui::vec2(86.0, 28.0)).clicked();
    });
    let matching = matching_candidates(candidates, filter);
    if copy {
        ui.ctx().copy_text(candidate_csv(&matching));
    }
    ui.add_space(4.0);
    ui.label(theme::body_text(
        format!(
            "{} matching / {} live candidates",
            matching.len(),
            candidates.len()
        ),
        12.0,
        theme::INK_SUBTLE,
    ));
    ui.add_space(4.0);
    let max_prob = matching
        .iter()
        .map(|candidate| candidate.probability)
        .fold(0.0_f64, f64::max)
        .max(1e-9);

    let mut scroll = egui::ScrollArea::vertical()
        .id_salt("predictive-candidate-scroll")
        .min_scrolled_height(150.0)
        .max_height(180.0);
    if filter_changed {
        scroll = scroll.vertical_scroll_offset(0.0);
    }
    let row_height = ui
        .text_style_height(&egui::TextStyle::Body)
        .max(ui.spacing().interact_size.y);
    scroll.show_rows(ui, row_height, matching.len(), |ui, rows| {
        for index in rows {
            let candidate = matching[index];
            ui.horizontal(|ui| {
                ui.add_sized(
                    [74.0, row_height],
                    egui::Label::new(theme::bold_text(
                        ui,
                        candidate.word.to_ascii_uppercase(),
                        13.0,
                        theme::INK_PRIMARY,
                    ))
                    .halign(egui::Align::Min),
                );
                ui.add_sized(
                    [78.0, row_height],
                    egui::Label::new(theme::mono_text(
                        format!("{:.3}%", candidate.probability * 100.0),
                        12.0,
                        theme::INK_PRIMARY,
                    ))
                    .halign(egui::Align::Max),
                );
                theme::paint_inline_bar(
                    ui,
                    68.0,
                    (candidate.probability / max_prob) as f32,
                    if candidate.fallback_support {
                        theme::TILE_PRESENT_BG
                    } else {
                        theme::ACCENT
                    },
                );
                ui.label(theme::body_text(
                    if candidate.fallback_support {
                        "fallback"
                    } else {
                        "modeled"
                    },
                    12.0,
                    theme::INK_SUBTLE,
                ));
            });
        }
    })
}

fn show_interactive_game_board(
    ui: &mut egui::Ui,
    container_width: f32,
    tile_size: f32,
    observations: &[(String, u8)],
    current_guess: &str,
    current_feedback: [u8; 5],
    game_active: bool,
) -> Option<usize> {
    let row_width = 5.0 * tile_size + 4.0 * BOARD_TILE_GAP;
    let left_pad = ((container_width - row_width) * 0.5).max(0.0);
    let mut clicked_tile = None;

    for row in 0..6.max(observations.len()) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = BOARD_TILE_GAP;
            if left_pad > 0.5 {
                ui.add_space(left_pad - BOARD_TILE_GAP.min(left_pad));
            }

            if let Some((guess, pattern)) = observations.get(row) {
                let letters: Vec<_> = guess.chars().collect();
                let feedback = decode_feedback(*pattern);
                for (col, value) in feedback.into_iter().enumerate() {
                    let letter = letters
                        .get(col)
                        .copied()
                        .map(|character| character.to_ascii_uppercase().to_string())
                        .unwrap_or_else(|| " ".to_string());
                    let (_, fill, fg) = tile_label_and_color(value);
                    let marker = feedback_marker(value);
                    let accessible = format!(
                        "Row {}, Letter {} {}: {}",
                        row + 1,
                        col + 1,
                        letter.trim(),
                        feedback_accessible_label(value)
                    );
                    theme::paint_display_board_tile(
                        ui,
                        tile_size,
                        &letter,
                        marker,
                        fill,
                        fg,
                        None,
                        Some(&accessible),
                    );
                }
            } else if row == observations.len() && game_active {
                let letters: Vec<_> = current_guess.chars().collect();
                for (col, value) in current_feedback.into_iter().enumerate() {
                    let letter = letters
                        .get(col)
                        .copied()
                        .map(|character| character.to_ascii_uppercase().to_string())
                        .unwrap_or_else(|| " ".to_string());
                    let (_, fill, fg) = tile_label_and_color(value);
                    let state = feedback_accessible_label(value);
                    let marker = feedback_marker(value);
                    let accessible = format!(
                        "{}: {state}",
                        format!("Letter {} {}", col + 1, letter.trim()).trim_end()
                    );
                    let response = theme::interactive_board_tile(
                        ui,
                        tile_size,
                        &letter,
                        marker,
                        fill,
                        fg,
                        accessible,
                        "Click to cycle feedback: Absent -> Present -> Correct",
                    );
                    if response.clicked() {
                        clicked_tile = Some(col);
                    }
                }
            } else {
                for _ in 0..5 {
                    theme::paint_display_board_tile(
                        ui,
                        tile_size,
                        " ",
                        " ",
                        theme::TILE_EMPTY_FILL,
                        theme::INK_SUBTLE,
                        Some(theme::TILE_EMPTY_BORDER),
                        None,
                    );
                }
            }
        });
        ui.add_space(BOARD_TILE_GAP);
    }

    clicked_tile
}

/// Read-only display board renderer (non-interactive; emits AccessKit Labels only).
#[cfg(test)]
pub(super) fn show_game_board(
    ui: &mut egui::Ui,
    observations: &[(String, u8)],
    current_guess: &str,
    current_feedback: [u8; 5],
) {
    ui.label(theme::body_text(
        "Tile markers: A absent / P present / C correct",
        12.0,
        theme::INK_SUBTLE,
    ));
    ui.add_space(4.0);
    for row in 0..6.max(observations.len()) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            let (letters, feedback, applied, is_draft) =
                if let Some((guess, pattern)) = observations.get(row) {
                    (
                        guess.chars().collect::<Vec<_>>(),
                        decode_feedback(*pattern),
                        true,
                        false,
                    )
                } else if row == observations.len() {
                    (
                        current_guess.chars().collect::<Vec<_>>(),
                        current_feedback,
                        false,
                        true,
                    )
                } else {
                    (Vec::new(), [0; 5], false, false)
                };
            for (column, value) in feedback.iter().copied().enumerate() {
                let letter = letters
                    .get(column)
                    .copied()
                    .map(|character| character.to_ascii_uppercase().to_string())
                    .unwrap_or_else(|| " ".to_string());
                let (fill, fg, border, marker) = if applied {
                    let (_, color, foreground) = tile_label_and_color(value);
                    (color, foreground, None, feedback_marker(value))
                } else if is_draft {
                    (
                        theme::TILE_DRAFT_FILL,
                        theme::INK_PRIMARY,
                        Some(theme::BORDER_SUBTLE),
                        " ",
                    )
                } else {
                    (
                        theme::TILE_EMPTY_FILL,
                        theme::INK_SUBTLE,
                        Some(theme::TILE_EMPTY_BORDER),
                        " ",
                    )
                };
                let accessible = if applied {
                    Some(format!(
                        "Row {}, Letter {} {}: {}",
                        row + 1,
                        column + 1,
                        letter.trim(),
                        feedback_accessible_label(value)
                    ))
                } else if letter != " " {
                    Some(format!("Draft letter {}: {}", column + 1, letter.trim()))
                } else {
                    None
                };
                theme::paint_display_board_tile(
                    ui,
                    48.0,
                    &letter,
                    marker,
                    fill,
                    fg,
                    border,
                    accessible.as_deref(),
                );
            }
        });
        ui.add_space(5.0);
    }
}
