package com.example.alexk.network

import android.content.Context
import android.content.SharedPreferences

/// The alexd base URL, held in memory and backed by app-private preferences.
///
/// Initialised from MainActivity.onCreate, which is enough only because alexk
/// has no background entry point today — no widget, no WorkManager job. Add one
/// and this must move to an Application subclass, or the worker will run against
/// the compiled-in default while the UI talks to the configured host.
object SettingsStore {
    /// The address baked in at build time from `ALEX_URL`, empty when the build
    /// had none -- in which case the app opens on the server setting rather
    /// than guessing a host.
    ///
    /// A public name that hairpins (resolves to the same daemon from inside the
    /// LAN and from mobile data) is the right thing to build with: one setting
    /// then covers home and away. A LAN-only name works at home and breaks
    /// away, which is the wrong way round.
    val DEFAULT: String = com.example.alexk.BuildConfig.ALEX_URL.trim().trimEnd('/')

    private const val PREFS = "alexk_settings"
    private const val KEY = "base_url"

    @Volatile
    private var cached: String = DEFAULT
    private var prefs: SharedPreferences? = null

    fun init(context: Context) {
        val p = context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        prefs = p
        val saved = p.getString(KEY, null)?.takeIf { it.isNotBlank() }
        cached = saved ?: DEFAULT
    }

    fun baseUrl(): String = cached

    /// True when no address is known yet, from the build or from the user.
    fun unset(): Boolean = cached.isBlank()

    fun save(url: String) {
        val n = normalise(url)
        cached = n
        prefs?.edit()?.putString(KEY, n)?.apply()
    }

    /// A host typed without a scheme becomes https, never http.
    ///
    /// alexd authenticates with a bearer token and can spend the OpenAI key, so
    /// the default has to fail closed: guessing http would put that token in
    /// clear on the first request against a public name. An explicit http:// is
    /// still honoured, for the hosts network_security_config.xml allows in clear.
    fun normalise(raw: String): String {
        var s = raw.trim().trimEnd('/')
        if (s.isEmpty()) return DEFAULT
        if (!s.startsWith("http://") && !s.startsWith("https://")) s = "https://$s"
        return s
    }
}
