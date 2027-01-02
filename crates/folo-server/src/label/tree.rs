//! A child process together with everything it starts, so that all of it can be ended at once.

use std::process::{Child, Command, Stdio};

/// The process tree of one child.
pub struct Tree {
    #[cfg(windows)]
    job: Option<windows::JobObject>,
}

impl Tree {
    /// Sets `cmd` up so that the process it starts can be tracked as a tree and has no console window.
    pub fn prepare(cmd: &mut Command) {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(windows::CREATE_NO_WINDOW | windows::CREATE_SUSPENDED);
        }
        #[cfg(not(any(unix, windows)))]
        let _ = cmd;
    }

    crate::util::delegate_methods! {
        /// Takes the just-spawned `child` of a [`Tree::prepare`]d command into a tree and lets it run.
        pub fn start(child: &Child) -> std::io::Result<Tree> => Self::start_inner(child, false);
        /// Like [`Tree::start`], but on Windows fails closed if a job object cannot be assigned.
        pub fn start_strict(child: &Child) -> std::io::Result<Tree> => Self::start_inner(child, true);
    }

    fn start_inner(child: &Child, require_job: bool) -> std::io::Result<Tree> {
        #[cfg(windows)]
        {
            let job = windows::JobObject::holding(child);
            if require_job && job.is_none() {
                return Err(std::io::Error::other("could not assign child process to a Windows job object"));
            }
            if !windows::resume(child.id()) {
                return Err(std::io::Error::other("the process was created but could not be started"));
            }
            Ok(Tree { job })
        }
        #[cfg(not(windows))]
        {
            let _ = (child, require_job);
            Ok(Tree {})
        }
    }

    /// Kills everything that is left of the tree, the child included, and reaps the child.
    pub fn kill(&self, child: &mut Child) {
        #[cfg(windows)]
        match &self.job {
            Some(job) => job.terminate(),
            None => quiet(Command::new("taskkill").args(["/T", "/F", "/PID", &child.id().to_string()])),
        }
        #[cfg(unix)]
        quiet(Command::new("kill").args(["-KILL", "--", &format!("-{}", child.id())]));
        let _ = child.kill();
        let _ = child.wait();
    }
}

#[cfg(any(unix, windows))]
fn quiet(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(windows::CREATE_NO_WINDOW);
    }
    let _ = cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status();
}

#[cfg(windows)]
mod windows {
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
        TerminateJobObject,
    };
    use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, THREAD_SUSPEND_RESUME};

    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    pub const CREATE_SUSPENDED: u32 = 0x0000_0004;

    pub struct JobObject(HANDLE);

    impl JobObject {
        pub fn holding(child: &Child) -> Option<JobObject> {
            // SAFETY: null security/name are valid; result is checked before wrapping.
            let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if handle.is_null() {
                return None;
            }
            let job = JobObject(handle);
            // SAFETY: `limits` is POD, zero-initialised with the kill-on-close flag and passed with its size.
            unsafe {
                let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                SetInformationJobObject(
                    job.0,
                    JobObjectExtendedLimitInformation,
                    (&raw const limits).cast(),
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
            }
            // SAFETY: `job.0` and `child`'s process handle are both valid.
            (unsafe { AssignProcessToJobObject(job.0, child.as_raw_handle() as HANDLE) } != 0).then_some(job)
        }

        pub fn terminate(&self) {
            // SAFETY: `self.0` is an owned job handle.
            unsafe { TerminateJobObject(self.0, 1) };
        }
    }

    impl Drop for JobObject {
        fn drop(&mut self) {
            // SAFETY: `self.0` is closed once on drop.
            unsafe { CloseHandle(self.0) };
        }
    }

    pub fn resume(pid: u32) -> bool {
        // SAFETY: ToolHelp snapshot and each thread handle are checked and closed.
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return false;
            }
            let mut entry: THREADENTRY32 = std::mem::zeroed();
            entry.dwSize = size_of::<THREADENTRY32>() as u32;
            let (mut resumed, mut more) = (false, Thread32First(snapshot, &mut entry));
            while more != 0 {
                if entry.th32OwnerProcessID == pid {
                    let thread = OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID);
                    if !thread.is_null() {
                        resumed |= ResumeThread(thread) != u32::MAX;
                        CloseHandle(thread);
                    }
                }
                more = Thread32Next(snapshot, &mut entry);
            }
            CloseHandle(snapshot);
            resumed
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn a_tree_whose_job_closes_ends_with_it() {
        let mut cmd = Command::new("cmd");
        cmd.args(["/C", "ping -n 30 127.0.0.1 > NUL"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        Tree::prepare(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        let tree = Tree::start(&child).unwrap();
        assert!(tree.job.is_some());
        drop(tree);
        let t0 = Instant::now();
        while child.try_wait().unwrap().is_none() {
            assert!(t0.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
