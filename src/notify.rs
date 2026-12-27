//! Desktop notifications for errors and warnings, through the freedesktop
//! notification service (`org.freedesktop.Notifications` on the session
//! D-Bus), which notification daemons such as dunst, mako, GNOME Shell,
//! KDE Plasma and xfce4-notifyd provide.
//!
//! Whoever meets an error or a warning the user should see hands a
//! [`Notice`] to a [`Notifier`], which never blocks: the notices are shown
//! by a thread of their own. [`Notifications`] decides there what is shown
//! (`notifications.enabled` and `level`) and which notification a notice
//! replaces: the same notice again (a shortcut pressed again while the
//! microphone stays muted) replaces the one shown before instead of stacking
//! up. A notice never holds dictated text, nor the output of an external
//! program or API (which may quote it): where an error carries that, the
//! notice says the details are in the log.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Context, Result};

use crate::config::{NotificationsConfig, NotifyLevel, NotifyUrgency};

/// How bad a [`Notice`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Dictation went on, but not as configured (the raw transcript was
    /// used instead of the LLM's, the text was not filtered).
    Warning,
    /// Dictation failed or cannot work; the error tone plays.
    Error,
}

/// An error or warning for the desktop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notice {
    pub level: Level,
    /// What happened, short: the notification's title.
    pub summary: String,
    /// Why, and how to fix it where diktat knows that.
    pub body: String,
}

impl Notice {
    pub fn error(summary: impl Into<String>, body: impl Into<String>) -> Notice {
        Notice {
            level: Level::Error,
            summary: summary.into(),
            body: body.into(),
        }
    }

    pub fn warning(summary: impl Into<String>, body: impl Into<String>) -> Notice {
        Notice {
            level: Level::Warning,
            summary: summary.into(),
            body: body.into(),
        }
    }
}

/// One notification as the service shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notification {
    pub level: Level,
    pub summary: String,
    pub body: String,
    pub urgency: NotifyUrgency,
    /// Milliseconds on screen; -1 = the service's default, 0 = until dismissed.
    pub timeout_ms: i32,
    /// The id of the notification this one replaces; 0 = none.
    pub replaces: u32,
}

/// A notification service, such as the one on the session bus.
pub trait NotificationService {
    /// Who runs the service now; another owner than before is another
    /// notification daemon, which knows none of the ids given earlier.
    fn owner(&mut self) -> Result<String>;

    /// Show `notification`; returns the id the service gave it.
    fn show(&mut self, notification: &Notification) -> Result<u32>;
}

/// How many notices are remembered with the id of their notification, so
/// that the same notice again replaces it.
const REMEMBERED: usize = 32;

/// Shows notices on a [`NotificationService`] as `notifications` in the
/// configuration says.
pub struct Notifications<S> {
    config: NotificationsConfig,
    service: S,
    /// (summary, body) of the notices shown last and their notifications'
    /// ids, oldest first.
    shown: VecDeque<((String, String), u32)>,
    /// Who ran the service when `shown` was filled.
    owner: Option<String>,
    /// Whether the last notification could not be shown, so that a missing
    /// service is reported once and not at every notice.
    failing: bool,
}

impl<S: NotificationService> Notifications<S> {
    pub fn new(config: &NotificationsConfig, service: S) -> Notifications<S> {
        Notifications {
            config: config.clone(),
            service,
            shown: VecDeque::new(),
            owner: None,
            failing: false,
        }
    }

    /// Whether `notice` is shown at all.
    pub fn wanted(&self, notice: &Notice) -> bool {
        self.config.enabled
            && match self.config.level {
                NotifyLevel::Error => notice.level >= Level::Error,
                NotifyLevel::Warning => notice.level >= Level::Warning,
            }
    }

    /// Show `notice`, if wanted, replacing the notification of the same
    /// notice shown before. A failure is logged, once while it lasts.
    pub fn notify(&mut self, notice: &Notice) {
        if !self.wanted(notice) {
            return;
        }
        let key = (notice.summary.clone(), notice.body.clone());
        let owner = match self.service.owner() {
            Ok(owner) => owner,
            Err(e) => return self.not_shown(e),
        };
        if self.owner.replace(owner.clone()) != Some(owner) {
            self.shown.clear();
        }
        let replaces = self
            .shown
            .iter()
            .position(|(shown, _)| *shown == key)
            .and_then(|i| self.shown.remove(i))
            .map_or(0, |(_, id)| id);
        let notification = Notification {
            level: notice.level,
            summary: notice.summary.clone(),
            body: notice.body.clone(),
            urgency: self.config.urgency,
            timeout_ms: self
                .config
                .timeout_ms
                .map_or(-1, |ms| i32::try_from(ms).unwrap_or(i32::MAX)),
            replaces,
        };
        match self.service.show(&notification) {
            Ok(id) => {
                if self.failing {
                    log::info!("desktop notifications are shown again");
                    self.failing = false;
                }
                self.shown.push_back((key, id));
                if self.shown.len() > REMEMBERED {
                    self.shown.pop_front();
                }
            }
            Err(e) => self.not_shown(e),
        }
    }

    fn not_shown(&mut self, e: anyhow::Error) {
        if self.failing {
            log::debug!("desktop notification not shown: {e:#}");
        } else {
            log::warn!(
                "desktop notifications cannot be shown ({e:#}); errors are still logged. \
                 Set notifications.enabled to false to stop trying. {}",
                SESSION_BUS_HINT
            );
            self.failing = true;
        }
    }
}

/// How to give the systemd user service the session bus.
pub const SESSION_BUS_HINT: &str = "Under systemd without a desktop environment run \
`systemctl --user import-environment DBUS_SESSION_BUS_ADDRESS` before starting the service.";

/// How many notices may wait to be shown; more are dropped.
const QUEUE: usize = 16;

/// Hands notices to the thread that shows them. Never blocks: when that
/// thread is stuck (a notification service that does not answer), notices
/// beyond a few are dropped. The default sends nothing.
#[derive(Debug, Clone, Default)]
pub struct Notifier {
    tx: Option<SyncSender<Notice>>,
    /// What the thread that shows the notices goes by.
    config: Arc<Mutex<NotificationsConfig>>,
}

impl Notifier {
    /// Show notices on the session bus as `config` says, from a thread of
    /// their own. With notifications off, it only waits for
    /// [`Notifier::configure`] to switch them on.
    pub fn start(config: &NotificationsConfig) -> Result<Notifier> {
        let (notifier, notices) = Notifier::channel();
        notifier.configure(config);
        let shared = notifier.config.clone();
        let mut notifications = Notifications::new(config, SessionBus::default());
        std::thread::Builder::new()
            .name("notifications".into())
            .spawn(move || {
                for notice in notices {
                    notifications.config = shared.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    notifications.notify(&notice);
                }
            })
            .context("cannot start the notification thread")?;
        Ok(notifier)
    }

    /// A notifier whose notices arrive on the receiver.
    pub fn channel() -> (Notifier, Receiver<Notice>) {
        let (tx, rx) = mpsc::sync_channel(QUEUE);
        let notifier = Notifier {
            tx: Some(tx),
            ..Notifier::default()
        };
        (notifier, rx)
    }

    /// Show the notices from now on as `config` says.
    pub fn configure(&self, config: &NotificationsConfig) {
        *self.config.lock().unwrap_or_else(|e| e.into_inner()) = config.clone();
    }

    pub fn notify(&self, notice: Notice) {
        let Some(tx) = &self.tx else {
            return;
        };
        match tx.try_send(notice) {
            Ok(()) | Err(TrySendError::Disconnected(_)) => {}
            Err(TrySendError::Full(notice)) => {
                log::debug!(
                    "desktop notification dropped, too many wait: {}",
                    notice.summary
                )
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The notification service on the session bus
// ---------------------------------------------------------------------------

const DESTINATION: &str = "org.freedesktop.Notifications";
const PATH: &str = "/org/freedesktop/Notifications";
const INTERFACE: &str = "org.freedesktop.Notifications";
const APP_NAME: &str = "diktat";

/// How long a call to the notification service may take; a service that
/// does not answer in time counts as missing.
const CALL_TIMEOUT: Duration = Duration::from_secs(3);

/// The notification service on the session bus (`DBUS_SESSION_BUS_ADDRESS`,
/// else `$XDG_RUNTIME_DIR/bus`). Connects on first use and again after a
/// failure, so a notification daemon started later is found.
#[derive(Default)]
pub struct SessionBus {
    /// The bus address; `None` = the session bus of this session.
    address: Option<String>,
    connection: Option<Connected>,
}

struct Connected {
    proxy: zbus::Proxy<'static>,
    /// Whether the service reads the body as markup, so `<`, `>` and `&` in
    /// it must be escaped.
    markup: bool,
    /// The unique name of the service's owner when connected.
    owner: String,
}

async fn name_owner(proxy: &zbus::Proxy<'_>) -> zbus::Result<String> {
    let bus = zbus::fdo::DBusProxy::new(proxy.connection()).await?;
    let name = zbus::names::BusName::try_from(DESTINATION)?;
    let owner = bus.get_name_owner(name).await.map_err(zbus::Error::from)?;
    Ok(owner.to_string())
}

impl SessionBus {
    /// The service on the bus at `address` instead of the session bus.
    pub fn at(address: &str) -> SessionBus {
        SessionBus {
            address: Some(address.to_string()),
            connection: None,
        }
    }

    fn connect(&self) -> Result<Connected> {
        let builder = match &self.address {
            Some(address) => zbus::connection::Builder::address(address.as_str()),
            None => zbus::connection::Builder::session(),
        };
        zbus::block_on(async {
            let connection = builder
                .method_timeout(CALL_TIMEOUT)
                .build()
                .await
                .map_err(plain)
                .context("cannot connect to the session bus")?;
            let proxy = zbus::Proxy::new_owned(connection, DESTINATION, PATH, INTERFACE)
                .await
                .map_err(plain)
                .context("cannot reach the notification service")?;
            let capabilities: Vec<String> = proxy
                .call("GetCapabilities", &())
                .await
                .map_err(no_service)?;
            let owner = name_owner(&proxy).await.map_err(no_service)?;
            Ok(Connected {
                markup: capabilities.iter().any(|c| c == "body-markup"),
                owner,
                proxy,
            })
        })
    }

    /// Ask the notification service who it is, as `diktat check` names it.
    pub fn server_information(&self) -> Result<ServerInformation> {
        let Connected { proxy, .. } = self.connect()?;
        let (name, vendor, version, _spec): (String, String, String, String) =
            zbus::block_on(proxy.call("GetServerInformation", &())).map_err(no_service)?;
        Ok(ServerInformation {
            name,
            vendor,
            version,
        })
    }
}

impl NotificationService for SessionBus {
    fn owner(&mut self) -> Result<String> {
        if let Some(connected) = &self.connection {
            if let Ok(owner) = zbus::block_on(name_owner(&connected.proxy)) {
                if owner == connected.owner {
                    return Ok(owner);
                }
            }
        }
        self.connection = None;
        let connected = self.connect()?;
        Ok(self.connection.insert(connected).owner.clone())
    }

    fn show(&mut self, notification: &Notification) -> Result<u32> {
        let connected = match &self.connection {
            Some(connected) => connected,
            None => {
                let connected = self.connect()?;
                self.connection.insert(connected)
            }
        };
        let body = if connected.markup {
            escape_markup(&notification.body)
        } else {
            notification.body.clone()
        };
        let icon = match notification.level {
            Level::Error => "dialog-error",
            Level::Warning => "dialog-warning",
        };
        let urgency: u8 = match notification.urgency {
            NotifyUrgency::Low => 0,
            NotifyUrgency::Normal => 1,
            NotifyUrgency::Critical => 2,
        };
        let mut hints: HashMap<&str, zbus::Variant> = HashMap::new();
        hints.insert("urgency", urgency.into());
        let actions: Vec<&str> = Vec::new();
        let shown = zbus::block_on(connected.proxy.call::<_, _, u32>(
            "Notify",
            &(
                APP_NAME,
                notification.replaces,
                icon,
                notification.summary.as_str(),
                body.as_str(),
                actions,
                hints,
                notification.timeout_ms,
            ),
        ));
        // A service that went away is looked for again next time.
        shown.map_err(|e| {
            self.connection = None;
            no_service(e)
        })
    }
}

/// The error of a call to the notification service, said plainly when no
/// service runs.
fn no_service(e: zbus::Error) -> anyhow::Error {
    let missing = match &e {
        zbus::Error::FDO(e) => matches!(
            **e,
            zbus::fdo::Error::ServiceUnknown(_) | zbus::fdo::Error::NameHasNoOwner(_)
        ),
        zbus::Error::MethodError(name, _, _) => matches!(
            name.as_str(),
            "org.freedesktop.DBus.Error.ServiceUnknown"
                | "org.freedesktop.DBus.Error.NameHasNoOwner"
        ),
        _ => false,
    };
    if missing {
        anyhow!("no notification service runs on the session bus")
    } else {
        plain(e).context("the notification service failed")
    }
}

/// `e` without its sources: a zbus error repeats them in its message.
fn plain(e: zbus::Error) -> anyhow::Error {
    anyhow!("{e}")
}

/// `<`, `>` and `&` as the notification body markup writes them.
fn escape_markup(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
    }
    out
}

/// The notification service on the session bus, as `diktat check` names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerInformation {
    pub name: String,
    pub vendor: String,
    pub version: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Records what would be shown; fails while `down`.
    #[derive(Clone, Default)]
    struct FakeService {
        shown: Rc<RefCell<Vec<Notification>>>,
        down: Rc<RefCell<bool>>,
        owner: Rc<RefCell<String>>,
        /// The daemon exited; the next call starts a new one, as D-Bus
        /// activation does.
        gone: Rc<RefCell<bool>>,
    }

    impl NotificationService for FakeService {
        fn owner(&mut self) -> Result<String> {
            if *self.down.borrow() {
                anyhow::bail!("no notification service runs on the session bus");
            }
            if self.gone.replace(false) {
                *self.owner.borrow_mut() = ":1.99".into();
            }
            Ok(self.owner.borrow().clone())
        }

        fn show(&mut self, notification: &Notification) -> Result<u32> {
            if *self.down.borrow() {
                anyhow::bail!("no notification service runs on the session bus");
            }
            let mut shown = self.shown.borrow_mut();
            shown.push(notification.clone());
            // A replaced notification keeps its id.
            Ok(match notification.replaces {
                0 => shown.len() as u32,
                id => id,
            })
        }
    }

    fn config(yaml: &str) -> NotificationsConfig {
        let full = format!("notifications: {yaml}\nprofiles: {{a: {{model: m}}}}\n");
        crate::config::Config::from_yaml(&full)
            .unwrap()
            .resolve_with(&|_| None)
            .unwrap()
            .config
            .notifications
    }

    fn rig(yaml: &str) -> (Notifications<FakeService>, FakeService) {
        let service = FakeService::default();
        (Notifications::new(&config(yaml), service.clone()), service)
    }

    #[test]
    fn the_same_notice_again_replaces_its_notification() {
        let (mut n, service) = rig("{enabled: true}");
        let muted = Notice::error("Cannot record", "the microphone is muted");
        for _ in 0..5 {
            n.notify(&muted);
        }
        let shown = service.shown.borrow().clone();
        assert_eq!(shown.len(), 5);
        assert_eq!(shown[0].replaces, 0);
        assert!(shown[1..].iter().all(|s| s.replaces != 0));
        let first = 1;
        assert!(shown[1..].iter().all(|s| s.replaces == first));

        // Another notice is a notification of its own, and the first one
        // still replaces its own.
        n.notify(&Notice::error("Dictation failed", "model x is missing"));
        n.notify(&muted);
        let shown = service.shown.borrow().clone();
        assert_eq!(shown[5].replaces, 0);
        assert_eq!(shown[6].replaces, first);
    }

    #[test]
    fn a_new_notification_daemon_is_given_no_old_ids() {
        let (mut n, service) = rig("{enabled: true}");
        *service.owner.borrow_mut() = ":1.10".into();
        let muted = Notice::error("Cannot record", "the microphone is muted");
        n.notify(&muted);
        n.notify(&muted);
        assert_ne!(service.shown.borrow()[1].replaces, 0);
        // The daemon exits and is started again by the next call.
        *service.gone.borrow_mut() = true;
        n.notify(&muted);
        assert_eq!(service.shown.borrow().len(), 3, "the notice is shown");
        assert_eq!(service.shown.borrow()[2].replaces, 0);
        assert!(!n.failing);
        n.notify(&muted);
        assert_ne!(service.shown.borrow()[3].replaces, 0);
    }

    #[test]
    fn only_a_bounded_number_of_notices_is_remembered() {
        let (mut n, service) = rig("{enabled: true}");
        for i in 0..REMEMBERED * 3 {
            n.notify(&Notice::error("Dictation failed", format!("error {i}")));
        }
        assert!(n.shown.len() <= REMEMBERED);
        // The latest is still replaced.
        let last = format!("error {}", REMEMBERED * 3 - 1);
        n.notify(&Notice::error("Dictation failed", last));
        assert_ne!(service.shown.borrow().last().unwrap().replaces, 0);
    }

    #[test]
    fn disabled_notifications_show_nothing() {
        let (mut n, service) = rig("{enabled: false}");
        n.notify(&Notice::error("Cannot record", "muted"));
        n.notify(&Notice::warning("Post-processing failed", "timeout"));
        assert!(service.shown.borrow().is_empty());
        // A reload can switch them on for a notifier that started disabled.
        let notifier = Notifier::start(&config("{enabled: false}")).unwrap();
        assert!(!notifier.config.lock().unwrap().enabled);
        notifier.clone().configure(&config("{enabled: true}"));
        assert!(notifier.config.lock().unwrap().enabled);
    }

    #[test]
    fn the_level_decides_whether_warnings_are_shown() {
        let error = Notice::error("Cannot record", "muted");
        let warning = Notice::warning("Text filter failed", "it exited with status 1");

        let (mut n, service) = rig("{level: error}");
        n.notify(&warning);
        n.notify(&error);
        let shown = service.shown.borrow();
        assert_eq!(shown.len(), 1);
        assert_eq!(shown[0].summary, "Cannot record");
        assert_eq!(shown[0].level, Level::Error);

        let (mut n, service) = rig("{level: warning}");
        n.notify(&warning);
        n.notify(&error);
        let shown = service.shown.borrow();
        assert_eq!(shown.len(), 2);
        assert_eq!(shown[0].level, Level::Warning);
    }

    #[test]
    fn urgency_and_timeout_come_from_the_configuration() {
        let (mut n, service) = rig("{urgency: critical, timeout_ms: 8000}");
        n.notify(&Notice::error("Cannot record", "muted"));
        let (mut d, default) = rig("{timeout_ms: null}");
        d.notify(&Notice::error("Cannot record", "muted"));
        let shown = &service.shown.borrow()[0];
        assert_eq!(shown.urgency, NotifyUrgency::Critical);
        assert_eq!(shown.timeout_ms, 8000);
        // No timeout: the service's own.
        assert_eq!(default.shown.borrow()[0].timeout_ms, -1);
    }

    #[test]
    fn a_missing_service_is_tried_again_without_failing_anything() {
        let (mut n, service) = rig("{enabled: true}");
        *service.down.borrow_mut() = true;
        for _ in 0..3 {
            n.notify(&Notice::error("Cannot record", "muted"));
        }
        assert!(n.failing);
        assert!(service.shown.borrow().is_empty());
        // A notification daemon started later shows the next notice.
        *service.down.borrow_mut() = false;
        n.notify(&Notice::error("Cannot record", "muted"));
        assert!(!n.failing);
        assert_eq!(service.shown.borrow().len(), 1);
        assert_eq!(service.shown.borrow()[0].replaces, 0);
    }

    #[test]
    fn a_notifier_never_blocks() {
        let (notifier, notices) = Notifier::channel();
        // Nobody reads: the queue fills, and the rest is dropped at once.
        for i in 0..QUEUE * 4 {
            notifier.notify(Notice::error("Cannot record", format!("{i}")));
        }
        assert_eq!(notices.try_iter().count(), QUEUE);
        // The default notifier sends nothing anywhere.
        Notifier::default().notify(Notice::error("Cannot record", "muted"));
        // Nor does one whose thread is gone.
        drop(notices);
        notifier.notify(Notice::error("Cannot record", "muted"));
    }

    #[test]
    fn markup_characters_are_escaped() {
        assert_eq!(
            escape_markup("run `wpctl set-default <id>` & retry"),
            "run `wpctl set-default &lt;id&gt;` &amp; retry"
        );
    }

    #[test]
    fn without_a_bus_the_service_is_reported_missing_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let address = format!("unix:path={}/no-bus", dir.path().display());
        let started = std::time::Instant::now();
        let mut bus = SessionBus::at(&address);
        let shown = bus.show(&Notification {
            level: Level::Error,
            summary: "Cannot record".into(),
            body: "muted".into(),
            urgency: NotifyUrgency::Normal,
            timeout_ms: -1,
            replaces: 0,
        });
        let error = format!("{:#}", shown.unwrap_err());
        assert!(
            error.starts_with("cannot connect to the session bus: "),
            "{error}"
        );
        assert!(bus.server_information().is_err());
        assert!(started.elapsed() < CALL_TIMEOUT);
    }

    #[test]
    fn a_missing_service_is_named_plainly_once() {
        let unknown =
            "The name org.freedesktop.Notifications was not provided by any .service files";
        let e = zbus::Error::FDO(Box::new(zbus::fdo::Error::ServiceUnknown(unknown.into())));
        assert_eq!(
            format!("{:#}", no_service(e)),
            "no notification service runs on the session bus"
        );
        // Any other failure keeps zbus' message, once.
        let e = zbus::Error::FDO(Box::new(zbus::fdo::Error::AccessDenied("not you".into())));
        let message = format!("{:#}", no_service(e));
        assert!(
            message.starts_with("the notification service failed: "),
            "{message}"
        );
        assert_eq!(message.matches("not you").count(), 1, "{message}");
    }
}
