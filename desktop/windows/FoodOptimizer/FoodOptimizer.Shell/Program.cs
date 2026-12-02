using System.Diagnostics;
using System.Globalization;
using FoodOptimizer.Core;
using FoodOptimizer.Core.Windows;

namespace FoodOptimizer.Shell;

static class Program
{
    [STAThread]
    static int Main()
    {
        // A language switch: the window that started this one is closing;
        // its single-instance claim, settings and WebView2 folder are free
        // once it has gone.
        var after = Relaunch.After(Environment.GetCommandLineArgs()[1..]);
        if (after is { } oldPid) WaitForExit(oldPid);
        // The tab to reopen goes to this launch's app, never further.
        var openTab = Relaunch.OpenTab(Environment.GetEnvironmentVariable(Relaunch.OpenTabVariable));
        Environment.SetEnvironmentVariable(Relaunch.OpenTabVariable, null);

        var paths = UserPaths.Resolve(Environment.GetEnvironmentVariable,
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile));
        Directory.CreateDirectory(paths.StateDir);
        var log = new ShellLog(paths.ShellLogPath);
        var layout = InstallLayout.FromExeDirectory(Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory));
        // D1: a per-user copy on a PC with the IT copy opens the IT copy and
        // quits, before it holds any name: the IT copy then runs this copy's
        // own uninstaller. The IT copy never hands off.
        if (ItCopyHandoff.Run(layout, log)) return 0;

        WinShell.SetAppUserModelId(AppIdentity.AppUserModelId);
        ApplicationConfiguration.Initialize();
        Application.SetUnhandledExceptionMode(UnhandledExceptionMode.CatchException);
        var settings = ShellSettings.Load(paths.SettingsPath);
        var language = Language.Resolve(settings.Language, CultureInfo.CurrentUICulture);
        var messages = Messages.LoadEmbedded(language);
        ShellDialogs.Messages = messages;

        // One window per user: a second launch brings the first one back.
        MainForm? window = null;
        var instance = SingleInstance.TryAcquire(AppIdentity.SingleInstanceMutex, AppIdentity.ActivateEvent,
            () => window?.BringBack());
        if (instance == null)
        {
            SingleInstance.SignalFirst(AppIdentity.ActivateEvent);
            return 0;
        }

        ShellLog.Rotate(paths.ShellLogPath);
        log.Write("shell.start", AppIdentity.Version);
        log.Write("language", language);
        if (after is { } waited) log.Write("relaunch.after", waited.ToString(CultureInfo.InvariantCulture));
        // The name the installer and uninstaller of this copy's scope check.
        using var installerMutex = InstallerMutex.Hold(layout.RunningMutex, log);

        if (!WebViewRuntimePresent(log))
        {
            ShellDialogs.Info(null, messages.Text("webview2.missing.title"), messages.Text("webview2.missing.body"));
            return 0;
        }
        if (layout.MissingForPage() is { Count: > 0 } missing)
        {
            log.Write("page.missing", string.Join(";", missing));
            ShellDialogs.Info(null, messages.Text("error.missing_part.title"), messages.Text("error.missing_part.body"));
            return 0;
        }

        // D1: an all-users copy hands this user's per-user copy, if any, to
        // that copy's own uninstaller (started here, not waited for).
        PerUserCleanup.Run(layout, log);

        var crashed = 0;
        void Crash(Exception? ex)
        {
            if (Interlocked.Exchange(ref crashed, 1) == 1) return;
            log.Write("shell.crash", ex?.GetType().FullName ?? "unknown");
            window?.EmergencyShutdown();
            // An unhandled exception may come on a pool (MTA) thread; the
            // dialog needs an STA thread.
            try { StaThread.Run(() => ShellDialogs.Info(null, messages.Text("error.stopped.title"), messages.Text("error.shell_crashed.body"))); }
            catch (Exception) { }
            Environment.Exit(1);
        }
        Application.ThreadException += (_, e) => Crash(e.Exception);
        AppDomain.CurrentDomain.UnhandledException += (_, e) => Crash(e.ExceptionObject as Exception);

        using (window = new MainForm(messages, paths, layout, settings, log, language, openTab) { Instance = instance })
            Application.Run(window);
        instance.Release();
        log.Write("shell.quit");
        return 0;
    }

    /// <summary>Waits up to <see cref="Relaunch.AfterTimeout"/> for the
    /// Food Optimizer process <paramref name="pid"/> to exit (gone
    /// already, or that pid is now another program's: at once).</summary>
    static void WaitForExit(int pid)
    {
        try
        {
            using var old = Process.GetProcessById(pid);
            using var self = Process.GetCurrentProcess();
            if (string.Equals(old.ProcessName, self.ProcessName, StringComparison.OrdinalIgnoreCase))
                old.WaitForExit(Relaunch.AfterTimeout);
        }
        catch (Exception)
        {
        }
    }

    /// <summary>The WebView2 runtime is installed (the shell can't show anything without it).</summary>
    static bool WebViewRuntimePresent(ShellLog log)
    {
        try
        {
            var version = Microsoft.Web.WebView2.Core.CoreWebView2Environment.GetAvailableBrowserVersionString();
            if (!string.IsNullOrEmpty(version)) return true;
            log.Write("webview.missing");
        }
        catch (Exception e)
        {
            log.Write("webview.missing", e.GetType().Name);
        }
        return false;
    }
}
