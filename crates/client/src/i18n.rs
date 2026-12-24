pub const LOCALE_STORAGE_KEY: &str = "kaze.locale";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Locale {
    Uk,
    #[default]
    En,
}

impl Locale {
    pub fn from_language_tag(tag: &str) -> Self {
        let normalized = tag.trim().to_ascii_lowercase();
        if normalized == "uk" || normalized.starts_with("uk-") || normalized.starts_with("uk_") {
            Self::Uk
        } else {
            Self::En
        }
    }

    pub fn resolve(saved: Option<Self>, system_tags: &[&str]) -> Self {
        if let Some(locale) = saved {
            return locale;
        }
        system_tags
            .iter()
            .map(|tag| tag.trim())
            .find(|tag| !tag.is_empty())
            .map_or(Self::En, Self::from_language_tag)
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::Uk => "uk",
            Self::En => "en",
        }
    }

    pub fn from_code(code: &str) -> Option<Self> {
        match code.trim().to_ascii_lowercase().as_str() {
            "uk" => Some(Self::Uk),
            "en" => Some(Self::En),
            _ => None,
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            Self::Uk => Self::En,
            Self::En => Self::Uk,
        }
    }

    pub const fn strings(self) -> &'static Strings {
        match self {
            Self::Uk => &UK,
            Self::En => &EN,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Strings {
    pub title: &'static str,
    pub title_prompt: &'static str,
    pub play: &'static str,
    pub mode_classic: &'static str,
    pub mode_zen: &'static str,
    pub pause: &'static str,
    pub resume: &'static str,
    pub restart: &'static str,
    pub settings: &'static str,
    pub language_label: &'static str,
    pub sound_on: &'static str,
    pub sound_off: &'static str,
    pub gates_label: &'static str,
    pub best_label: &'static str,
    pub daily_tab: &'static str,
    pub all_time_tab: &'static str,
    pub name_prompt: &'static str,
    pub save: &'static str,
    pub offline_notice: &'static str,
    pub wetness_label: &'static str,
    pub speed_label: &'static str,
    pub streak_label: &'static str,
    pub best_streak_label: &'static str,
    pub paused_label: &'static str,
    pub crashed_title: &'static str,
    pub language_toggle: &'static str,
    pub route_endless: &'static str,
    pub route_daily: &'static str,
    pub leaderboard_btn: &'static str,
    pub stats_title: &'static str,
    pub distance_label: &'static str,
    pub runs_label: &'static str,
    pub lanterns_label: &'static str,
    pub max_speed_label: &'static str,
    pub daily_best_label: &'static str,
    pub edit_name: &'static str,
    pub skip: &'static str,
    pub close: &'static str,
    pub your_best_marker: &'static str,
    pub name_placeholder: &'static str,
    pub empty_leaderboard: &'static str,
}

pub const UK: Strings = Strings {
    title: "KAZE",
    title_prompt: "Торкнись або натисни Пробіл",
    play: "Почати",
    mode_classic: "Класика",
    mode_zen: "Дзен",
    pause: "Пауза",
    resume: "Продовжити",
    restart: "Ще раз",
    settings: "Налаштування",
    language_label: "Мова",
    sound_on: "Звук увімк.",
    sound_off: "Звук вимк.",
    gates_label: "Брами",
    best_label: "Рекорд",
    daily_tab: "Сьогодні",
    all_time_tab: "За весь час",
    name_prompt: "Як підписати твого журавлика?",
    save: "Зберегти",
    offline_notice: "Рейтинг недоступний офлайн — політ працює без обмежень.",
    wetness_label: "Волога",
    speed_label: "Швидкість",
    streak_label: "Серія",
    best_streak_label: "Найкраща серія",
    paused_label: "На паузі",
    crashed_title: "Політ завершено",
    language_toggle: "UA",
    route_endless: "Безмежний",
    route_daily: "Денний",
    leaderboard_btn: "Рейтинг",
    stats_title: "Мій шлях",
    distance_label: "Дистанція",
    runs_label: "Польотів",
    lanterns_label: "Ліхтарів",
    max_speed_label: "Макс. швидк.",
    daily_best_label: "Сьогодні",
    edit_name: "Ім'я",
    skip: "Пропустити",
    close: "Закрити",
    your_best_marker: "Твій рекорд",
    name_placeholder: "Олена",
    empty_leaderboard: "Ще немає записів — стань першим!",
};

pub const EN: Strings = Strings {
    title: "KAZE",
    title_prompt: "Tap or press Space",
    play: "Play",
    mode_classic: "Classic",
    mode_zen: "Zen",
    pause: "Pause",
    resume: "Resume",
    restart: "Fly again",
    settings: "Settings",
    language_label: "Language",
    sound_on: "Sound on",
    sound_off: "Sound off",
    gates_label: "Gates",
    best_label: "Best",
    daily_tab: "Today",
    all_time_tab: "All time",
    name_prompt: "How should we sign your crane?",
    save: "Save",
    offline_notice: "Leaderboard is unavailable offline — flight works normally.",
    wetness_label: "Wetness",
    speed_label: "Speed",
    streak_label: "Streak",
    best_streak_label: "Best streak",
    paused_label: "Paused",
    crashed_title: "Flight ended",
    language_toggle: "EN",
    route_endless: "Endless",
    route_daily: "Daily",
    leaderboard_btn: "Board",
    stats_title: "Flight log",
    distance_label: "Distance",
    runs_label: "Flights",
    lanterns_label: "Lanterns",
    max_speed_label: "Top speed",
    daily_best_label: "Today",
    edit_name: "Name",
    skip: "Skip",
    close: "Close",
    your_best_marker: "Your best",
    name_placeholder: "Your name",
    empty_leaderboard: "No flights yet — be the first!",
};

#[cfg(target_arch = "wasm32")]
pub fn load_saved_locale() -> Option<Locale> {
    let storage = web_sys::window()?.local_storage().ok()??;
    let raw = storage.get_item(LOCALE_STORAGE_KEY).ok()??;
    Locale::from_code(&raw)
}

#[cfg(target_arch = "wasm32")]
pub fn save_locale(locale: Locale) {
    let Some(window) = web_sys::window() else {
        return;
    };
    let Ok(Some(storage)) = window.local_storage() else {
        return;
    };
    let _ = storage.set_item(LOCALE_STORAGE_KEY, locale.code());
}

#[cfg(target_arch = "wasm32")]
pub fn detect_browser_locale() -> Locale {
    let Some(window) = web_sys::window() else {
        return Locale::En;
    };
    let tag = window.navigator().language().unwrap_or_default();
    Locale::resolve(load_saved_locale(), &[tag.as_str()])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_fields(s: &Strings) -> [&'static str; 41] {
        [
            s.title,
            s.title_prompt,
            s.play,
            s.mode_classic,
            s.mode_zen,
            s.pause,
            s.resume,
            s.restart,
            s.settings,
            s.language_label,
            s.sound_on,
            s.sound_off,
            s.gates_label,
            s.best_label,
            s.daily_tab,
            s.all_time_tab,
            s.name_prompt,
            s.save,
            s.offline_notice,
            s.wetness_label,
            s.speed_label,
            s.streak_label,
            s.best_streak_label,
            s.paused_label,
            s.crashed_title,
            s.language_toggle,
            s.route_endless,
            s.route_daily,
            s.leaderboard_btn,
            s.stats_title,
            s.distance_label,
            s.runs_label,
            s.lanterns_label,
            s.max_speed_label,
            s.daily_best_label,
            s.edit_name,
            s.skip,
            s.close,
            s.your_best_marker,
            s.name_placeholder,
            s.empty_leaderboard,
        ]
    }

    #[test]
    fn language_tag_detection() {
        assert_eq!(Locale::from_language_tag("uk"), Locale::Uk);
        assert_eq!(Locale::from_language_tag("uk-UA"), Locale::Uk);
        assert_eq!(Locale::from_language_tag("uk_UA"), Locale::Uk);
        assert_eq!(Locale::from_language_tag("UK-ua"), Locale::Uk);
        assert_eq!(Locale::from_language_tag("  uk-UA  "), Locale::Uk);

        assert_eq!(Locale::from_language_tag("en-US"), Locale::En);
        assert_eq!(Locale::from_language_tag("ja-JP"), Locale::En);
        assert_eq!(Locale::from_language_tag("ukr"), Locale::En);
        assert_eq!(Locale::from_language_tag(""), Locale::En);
    }

    #[test]
    fn resolve_respects_saved_override_and_empty_tags() {
        assert_eq!(Locale::resolve(Some(Locale::En), &["uk-UA"]), Locale::En);
        assert_eq!(Locale::resolve(Some(Locale::Uk), &["en-US"]), Locale::Uk);
        assert_eq!(Locale::resolve(None, &[]), Locale::En);
        assert_eq!(Locale::resolve(None, &["", "   "]), Locale::En);
        assert_eq!(Locale::resolve(None, &["", "uk-UA"]), Locale::Uk);
        assert_eq!(Locale::resolve(None, &["ja-JP", "uk-UA"]), Locale::En);
    }

    #[test]
    fn code_roundtrip_and_toggle() {
        assert_eq!(Locale::Uk.code(), "uk");
        assert_eq!(Locale::En.code(), "en");
        assert_eq!(Locale::from_code("uk"), Some(Locale::Uk));
        assert_eq!(Locale::from_code("UK"), Some(Locale::Uk));
        assert_eq!(Locale::from_code("en"), Some(Locale::En));
        assert_eq!(Locale::from_code(" en "), Some(Locale::En));
        assert_eq!(Locale::from_code("fr"), None);

        assert_eq!(Locale::Uk.toggle(), Locale::En);
        assert_eq!(Locale::En.toggle(), Locale::Uk);
    }

    #[test]
    fn language_toggle_shows_active_language() {
        assert_eq!(Locale::Uk.strings().language_toggle, "UA");
        assert_eq!(Locale::En.strings().language_toggle, "EN");
    }

    #[test]
    fn all_uk_and_en_strings_are_non_empty() {
        for field in all_fields(Locale::Uk.strings()) {
            assert!(!field.trim().is_empty());
        }
        for field in all_fields(Locale::En.strings()) {
            assert!(!field.trim().is_empty());
        }
    }
}
