//! Saving and opening workflow files from the window: the New, Open, Save, and Save As actions,
//! workflow state, and the unsaved-changes guard.
//!
//! [`Files`] remembers which file the workflow came from and which document state was saved, so it
//! can tell whether closing or replacing the workflow would lose work. An action that would
//! discard the workflow asks whether to save it first.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, TryRecvError};

use combobee_agent::event::WakeCallback;
use combobee_utils::i18n::{LocalizedDynamicText, localized};
use combobee_workflow::Workflow;
use combobee_workflow::document::{self, DocumentError, EXTENSION};
use rfd::{AsyncFileDialog, AsyncMessageDialog, MessageButtons, MessageDialogResult, MessageLevel};
use tokio::runtime::Handle;
use winit::window::Window;

use super::dialogs::{Dialogs, PathDialog, PathTarget};

const DEFAULT_FILE_NAME: &str = "workflow";

/// What the workspace must do after a file action finished.
pub(super) enum Effect {
    /// Continue with this workflow in place of the current one.
    Replace(Workflow),
    /// The window may close.
    Close,
}

/// What to do once any unsaved changes are dealt with.
#[derive(Clone, Copy)]
enum Intent {
    New,
    Open,
    Close,
}

enum PathPurpose {
    Open,
    SaveAs(Option<Intent>),
}

struct Dialog {
    intent: Intent,
    reply: Receiver<MessageDialogResult>,
}

/// The file the workflow belongs to and the dialogs in flight. See the
/// [module documentation](self).
pub(super) struct Files {
    runtime: Handle,
    wake: WakeCallback,
    /// The dialogs' owner window; `None` until the window exists.
    window: Option<Arc<Window>>,
    /// The file the workflow was last saved to or opened from.
    path: Option<PathBuf>,
    /// The workflow's document state at the last save, open, or new.
    saved_document_id: u64,
    dialog: Option<Dialog>,
    path_purpose: Option<PathPurpose>,
}

impl Files {
    /// Creates the state for an empty, unsaved workflow. Dialogs run on `runtime` and call `wake`
    /// when they are answered.
    pub(super) fn new(runtime: Handle, wake: WakeCallback) -> Self {
        Self {
            runtime,
            wake,
            window: None,
            path: None,
            saved_document_id: Workflow::new().document_id(),
            dialog: None,
            path_purpose: None,
        }
    }

    pub(super) fn attach_window(&mut self, window: Arc<Window>) {
        self.window = Some(window);
    }

    /// Whether a dialog is open, in which case no other file action can start.
    pub(super) fn busy(&self) -> bool {
        self.dialog.is_some() || self.path_purpose.is_some()
    }

    /// The window title: the file name, a star while there are unsaved changes, and the app name.
    pub(super) fn title(&self, workflow: &Workflow) -> String {
        let name = self.path.as_deref().and_then(Path::file_name).map_or_else(
            || localized!("Untitled", "未命名").into(),
            |name| name.to_string_lossy(),
        );
        let star = if self.is_dirty(workflow) { "*" } else { "" };
        format!("{name}{star} - ComboBee")
    }

    /// Starts a new empty workflow, after asking about unsaved changes.
    pub(super) fn new_workflow(
        &mut self,
        workflow: &Workflow,
        dialogs: &mut Dialogs,
    ) -> Option<Effect> {
        self.start(Intent::New, workflow, dialogs)
    }

    /// Lets the user pick a file to open, after asking about unsaved changes.
    pub(super) fn open(&mut self, workflow: &Workflow, dialogs: &mut Dialogs) -> Option<Effect> {
        self.start(Intent::Open, workflow, dialogs)
    }

    /// Asks about unsaved changes before the window closes. Returns [`Effect::Close`] at once
    /// when there are none.
    pub(super) fn close(&mut self, workflow: &Workflow, dialogs: &mut Dialogs) -> Option<Effect> {
        self.start(Intent::Close, workflow, dialogs)
    }

    /// Saves to the current file, or asks for a file name when the workflow has none.
    pub(super) fn save(&mut self, workflow: &Workflow, dialogs: &mut Dialogs) {
        if !self.busy() {
            self.save_then(None, workflow, dialogs);
        }
    }

    /// Asks for a file name and saves there.
    pub(super) fn save_as(&mut self, dialogs: &mut Dialogs) {
        if !self.busy() {
            self.pick_save_path(None, dialogs);
        }
    }

    /// Takes the answer of the open dialog, if it has been answered, and carries on with it.
    pub(super) fn poll(&mut self, workflow: &Workflow, dialogs: &mut Dialogs) -> Option<Effect> {
        let dialog = self.dialog.as_ref()?;
        let reply = match dialog.reply.try_recv() {
            Ok(reply) => reply,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => {
                self.dialog = None;
                return None;
            }
        };
        let intent = self.dialog.take()?.intent;
        match reply {
            MessageDialogResult::Yes => self.save_then(Some(intent), workflow, dialogs),
            MessageDialogResult::No => self.perform(intent, dialogs),
            _ => None,
        }
    }

    /// Carries out a completed workflow path dialog.
    pub(super) fn finish_path(
        &mut self,
        path: Option<PathBuf>,
        workflow: &Workflow,
        dialogs: &mut Dialogs,
    ) -> Option<Effect> {
        let purpose = self.path_purpose.take()?;
        let path = path?;
        match purpose {
            PathPurpose::Open => self.read(path),
            PathPurpose::SaveAs(then) => {
                let mut path = path;
                if path.extension().is_none() {
                    path.set_extension(EXTENSION);
                }
                if self.write(&path, workflow) {
                    then.and_then(|intent| self.perform(intent, dialogs))
                } else {
                    None
                }
            }
        }
    }

    /// Stops waiting for a workflow path dialog after the native dialog failed.
    pub(super) fn cancel_path(&mut self) {
        self.path_purpose = None;
    }

    fn is_dirty(&self, workflow: &Workflow) -> bool {
        workflow.document_id() != self.saved_document_id
    }

    fn start(
        &mut self,
        intent: Intent,
        workflow: &Workflow,
        dialogs: &mut Dialogs,
    ) -> Option<Effect> {
        if self.busy() || dialogs.busy() {
            return None;
        }
        if !self.is_dirty(workflow) {
            return self.perform(intent, dialogs);
        }
        let name = self.path.as_deref().and_then(Path::file_name).map_or_else(
            || localized!("the untitled workflow", "未命名的工作流").to_owned(),
            |name| format!("\"{}\"", name.to_string_lossy()),
        );
        let mut dialog = AsyncMessageDialog::new()
            .set_title(localized!("Unsaved changes", "未保存的更改"))
            .set_description(
                LocalizedDynamicText::new(
                    format!("Do you want to save the changes to {name}?"),
                    format!("是否保存对 {name} 的更改？"),
                )
                .render()
                .to_owned(),
            )
            .set_buttons(MessageButtons::YesNoCancel);
        if let Some(window) = &self.window {
            dialog = dialog.set_parent(window.as_ref());
        }
        let reply = self.ask(dialog.show());
        self.dialog = Some(Dialog { intent, reply });
        None
    }

    fn perform(&mut self, intent: Intent, dialogs: &mut Dialogs) -> Option<Effect> {
        match intent {
            Intent::New => {
                let workflow = Workflow::new();
                self.path = None;
                self.saved_document_id = workflow.document_id();
                Some(Effect::Replace(workflow))
            }
            Intent::Open => {
                self.pick_open_path(dialogs);
                None
            }
            Intent::Close => Some(Effect::Close),
        }
    }

    fn save_then(
        &mut self,
        then: Option<Intent>,
        workflow: &Workflow,
        dialogs: &mut Dialogs,
    ) -> Option<Effect> {
        let Some(path) = self.path.clone() else {
            self.pick_save_path(then, dialogs);
            return None;
        };
        if self.write(&path, workflow) {
            then.and_then(|intent| self.perform(intent, dialogs))
        } else {
            None
        }
    }

    /// Writes the workflow and remembers the file; tells the user when that fails.
    fn write(&mut self, path: &Path, workflow: &Workflow) -> bool {
        match document::save(workflow, path) {
            Ok(()) => {
                self.path = Some(path.to_owned());
                self.saved_document_id = workflow.document_id();
                true
            }
            Err(error) => {
                self.report(
                    combobee_workflow::LocalizedText::new("save", "保存"),
                    path,
                    &error,
                );
                false
            }
        }
    }

    /// Reads a workflow and remembers the file; tells the user when that fails.
    fn read(&mut self, path: PathBuf) -> Option<Effect> {
        match document::load(&path) {
            Ok(workflow) => {
                self.saved_document_id = workflow.document_id();
                self.path = Some(path);
                Some(Effect::Replace(workflow))
            }
            Err(error) => {
                self.report(
                    combobee_workflow::LocalizedText::new("open", "打开"),
                    &path,
                    &error,
                );
                None
            }
        }
    }

    fn pick_open_path(&mut self, dialogs: &mut Dialogs) {
        let mut dialog = AsyncFileDialog::new()
            .set_title(localized!("Open workflow", "打开工作流"))
            .add_filter(
                localized!("ComboBee workflow", "ComboBee 工作流"),
                &[EXTENSION],
            );
        if let Some(directory) = self.path.as_deref().and_then(Path::parent) {
            dialog = dialog.set_directory(directory);
        }
        if dialogs.pick(PathTarget::Workflow, PathDialog::OpenFile, dialog) {
            self.path_purpose = Some(PathPurpose::Open);
        }
    }

    fn pick_save_path(&mut self, then: Option<Intent>, dialogs: &mut Dialogs) {
        let file_name = self.path.as_deref().and_then(Path::file_name).map_or_else(
            || format!("{DEFAULT_FILE_NAME}.{EXTENSION}"),
            |name| name.to_string_lossy().into_owned(),
        );
        let mut dialog = AsyncFileDialog::new()
            .set_title(localized!("Save workflow", "保存工作流"))
            .set_file_name(file_name)
            .add_filter(
                localized!("ComboBee workflow", "ComboBee 工作流"),
                &[EXTENSION],
            );
        if let Some(directory) = self.path.as_deref().and_then(Path::parent) {
            dialog = dialog.set_directory(directory);
        }
        if dialogs.pick(PathTarget::Workflow, PathDialog::SaveFile, dialog) {
            self.path_purpose = Some(PathPurpose::SaveAs(then));
        }
    }

    fn report(&self, action: combobee_workflow::LocalizedText, path: &Path, error: &DocumentError) {
        let mut dialog = AsyncMessageDialog::new()
            .set_level(MessageLevel::Error)
            .set_title(
                LocalizedDynamicText::new(
                    format!("Could not {} the workflow", action.english),
                    format!("无法{}工作流", action.chinese),
                )
                .render()
                .to_owned(),
            )
            .set_description(format!("{}\n\n{error}", path.display()))
            .set_buttons(MessageButtons::Ok);
        if let Some(window) = &self.window {
            dialog = dialog.set_parent(window.as_ref());
        }
        self.runtime.spawn(dialog.show());
    }

    /// Runs `dialog` on the runtime and wakes the event loop with its answer.
    fn ask(
        &self,
        dialog: impl Future<Output = MessageDialogResult> + Send + 'static,
    ) -> Receiver<MessageDialogResult> {
        let (sender, receiver) = mpsc::channel();
        let wake = self.wake.clone();
        self.runtime.spawn(async move {
            let _ = sender.send(dialog.await);
            wake();
        });
        receiver
    }
}
