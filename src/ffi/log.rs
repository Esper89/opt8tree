use std::{panic, sync::atomic::{AtomicBool, Ordering as AtomicOrdering}};

/// Set up logging to the provided [BepInEx] logger.
///
/// This function should only be called once; subsequent calls will panic. This both sets the logger
/// used by the [`log`] crate (which is used by this crate) and sets the panic handler used by Rust.
/// In the event of a panic, the panic handler will print a fatal log message and flush the log.
/// This may be used with `panic = "abort"`.
///
/// The `level_enabled` function should report if the provided log level is enabled or not. The
/// `log_message` function should write the provided message to the log at the provided log level;
/// its `ptr` argument is a pointer to the ([UTF-8] encoded) bytes of the message, and its `len`
/// argument is the length of the message in bytes. The `flush_log` function should ensure that all
/// in-memory buffers for the persistent log file have been flushed to the disk; it may be called
/// immediately before aborting the process.
///
/// This function requires the `log` crate feature.
///
/// # Safety
///
/// `log_message` must be safe to call from any thread, including multiple times concurrently on
/// multiple threads. Its safety contract must be exactly as follows:
///
/// > `log_message` may assume its `ptr` argument refers to a valid string of `len` [UTF-8] encoded
/// > bytes for the duration of the call. It must not mutate the bytes, and it must not read the
/// > bytes after it has returned. It may assume its `len` argument is non-negative.
///
/// [BepInEx]: https://github.com/BepInEx/BepInEx
/// [UTF-8]: https://en.wikipedia.org/wiki/UTF-8
pub unsafe fn init_bepinex_logger(
    level_enabled: extern "C" fn(level: BepinexLogLevel) -> bool,
    log_message: unsafe extern "C" fn(level: BepinexLogLevel, ptr: *const u8, len: i32),
    flush_log: extern "C" fn(),
) {
    static CALLED: AtomicBool = AtomicBool::new(false);
    assert!(!CALLED.swap(true, AtomicOrdering::SeqCst), "tried to initialize logger twice");

    let logger = BepinexLogger { level_enabled, log_message, flush_log };

    panic::set_hook(Box::new(move |info| {
        if logger.level_enabled(BepinexLogLevel::Fatal) {
            let msg = match (info.location(), info.payload_as_str()) {
                (Some(at), Some(msg)) => format!("panic ({at}) > {msg}"),
                (None, Some(msg)) => format!("panic > {msg}"),
                (Some(at), None) => format!("panic ({at})"),
                (None, None) => "panic".to_owned(),
            };

            logger.log_message(BepinexLogLevel::Fatal, &msg);
        }

        logger.flush_log();
    }));

    log::set_boxed_logger(Box::new(logger)).expect("logger should not have been set already");
}

#[derive(Copy, Clone)]
struct BepinexLogger {
    level_enabled: extern "C" fn(level: BepinexLogLevel) -> bool,
    log_message: unsafe extern "C" fn(level: BepinexLogLevel, ptr: *const u8, len: i32),
    flush_log: extern "C" fn(),
}

impl BepinexLogger {
    fn level_enabled(&self, level: BepinexLogLevel) -> bool {
        (self.level_enabled)(level)
    }

    fn log_message(&self, level: BepinexLogLevel, msg: &str) {
        let len = i32::try_from(msg.len()).expect("log message too large");

        // SAFETY: `msg.as_ptr()` is a valid pointer to a string of length `len`. `len` is not
        // negative.
        unsafe { (self.log_message)(level, msg.as_ptr(), len) }
    }

    fn flush_log(&self) {
        (self.flush_log)()
    }
}

impl log::Log for BepinexLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        self.level_enabled(BepinexLogLevel::from_log(metadata.level()))
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            let t = record.target();
            let a = record.args();

            let file = record.file().and_then(|f| record.line().map(|l| (f, l)));
            let msg = match (record.level(), file) {
                (log::Level::Error, Some((f, l))) => format!("{t} ({f}:{l}) > {a}"),
                (log::Level::Trace, _) => format!("{t} [TRACE] > {a}"),
                (_, _) => format!("{t} > {a}"),
            };

            self.log_message(BepinexLogLevel::from_log(record.level()), &msg);
        }
    }

    fn flush(&self) {
        self.flush_log()
    }
}

/// The level of a log message, for use with a [BepInEx] logger.
///
/// This type can be passed over FFI.
///
/// This type requires the `log` crate feature.
///
/// [BepInEx]: https://github.com/BepInEx/BepInEx
#[repr(i32)]
pub enum BepinexLogLevel {
    /// A fatal error has occurred, which cannot be recovered from.
    Fatal = 1,

    /// An error has occurred, but can be recovered from.
    Error = 2,

    /// A warning has been produced, but does not necessarily mean that something wrong has
    /// happened.
    Warning = 4,

    /// An important message that should be displayed to the user.
    Message = 8,

    /// A message of low importance.
    Info = 16,

    /// A message that would likely only interest a developer.
    Debug = 32,
}

impl BepinexLogLevel {
    fn from_log(level: log::Level) -> Self {
        match level {
            log::Level::Error => BepinexLogLevel::Error,
            log::Level::Warn => BepinexLogLevel::Warning,
            log::Level::Info => BepinexLogLevel::Info,
            log::Level::Debug => BepinexLogLevel::Debug,
            log::Level::Trace => BepinexLogLevel::Debug,
        }
    }
}
