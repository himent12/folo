//! What an empty Runs or Models page asks for first: a dataset, then a run. The empty state says
//! it and carries the button that does it.

use folo_ui::{AnyElement, Context, IntoElement, Window};

use crate::app::{FoloApp, Route};

/// The step a person on an empty server takes next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstStep {
    /// No dataset yet: training needs one.
    AddDataset,
    /// Datasets, but no run yet.
    NewRun,
    /// Nothing to ask for (runs are under way, or the lists are still loading).
    Wait,
}

/// The next step from what the server has (`None`: that list isn't in yet).
pub fn first_step(datasets: Option<usize>, runs: Option<usize>) -> FirstStep {
    match (datasets, runs) {
        (Some(0), _) => FirstStep::AddDataset,
        (Some(_), Some(0)) => FirstStep::NewRun,
        _ => FirstStep::Wait,
    }
}

impl FoloApp {
    /// Open the folder picker on the Datasets page, including from empty states.
    pub(in crate::screens) fn add_first_dataset(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        self.navigate(Route::Datasets, w, cx);
        self.add_dataset_folder(w, cx);
    }

    /// Open a fresh training form without preselecting a dataset.
    pub(in crate::screens) fn start_new_run(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        self.open_new_run(None, w, cx);
    }

    /// The server's next step, from the lists it has sent.
    pub(crate) fn next_first_step(&self) -> FirstStep {
        first_step(self.store.datasets.ready().map(Vec::len), self.store.runs.ready().map(Vec::len))
    }

    /// The button for `step`: Add dataset (to Datasets, with the folder picker open, as Overview's
    /// Getting started does) or New run.
    pub(crate) fn first_step_button(
        &self,
        key: &str,
        step: FirstStep,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let button = match step {
            FirstStep::AddDataset => {
                self.kit(window, cx).pri(key, "Add dataset", "icons/plus.svg", FoloApp::add_first_dataset)
            }
            FirstStep::NewRun => {
                self.kit(window, cx).pri(key, "New run", "icons/plus.svg", FoloApp::start_new_run)
            }
            FirstStep::Wait => return None,
        };
        Some(button.into_any_element())
    }
}
