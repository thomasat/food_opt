using System.Globalization;

namespace FoodOptimizer.Core;

/// <summary>The app's language: English or Spanish, one per run. The
/// choice saved in settings.json wins; with none, the Windows display
/// language decides (any Spanish gives Spanish).</summary>
public static class Language
{
    public const string English = "en", Spanish = "es";

    /// <summary>One of the languages the app has.</summary>
    public static bool IsKnown(string? lang) => lang is English or Spanish;

    public static string Resolve(string? saved, CultureInfo ui) =>
        IsKnown(saved) ? saved! : ui.TwoLetterISOLanguageName == Spanish ? Spanish : English;

    /// <summary>The web view's language (CoreWebView2EnvironmentOptions.Language):
    /// it sets how typed numbers are read, so Spanish reads "1,5" as 1.5.
    /// Null in English: the web view keeps the Windows language, as before
    /// Spanish existed, so a German or French PC still reads "1,5" as 1.5.</summary>
    public static string? WebViewTag(string lang) => lang == Spanish ? "es-ES" : null;
}

/// <summary>Switching the language restarts the app: the shell starts a
/// new FoodOptimizer.exe with --after its own pid, then closes. The new
/// one waits for it to exit before it claims the single instance, and
/// passes FOODOPT_OPEN_TAB on to the app, which reopens that tab.</summary>
public static class Relaunch
{
    public const string AfterArgument = "--after";
    public const string OpenTabVariable = "FOODOPT_OPEN_TAB", LanguageVariable = "FOODOPT_LANGUAGE",
        BusyFileVariable = "FOODOPT_BUSY_FILE";

    /// <summary>The longest the new shell waits for the old one.</summary>
    public static readonly TimeSpan AfterTimeout = TimeSpan.FromSeconds(10);

    /// <summary>The app's tabs: 0 Set up to 3 Review.</summary>
    public const int TabCount = 4;

    public static IReadOnlyList<string> Arguments(int pid) =>
        [AfterArgument, pid.ToString(CultureInfo.InvariantCulture)];

    /// <summary>The pid after "--after", or null.</summary>
    public static int? After(IReadOnlyList<string> args)
    {
        for (var i = 0; i + 1 < args.Count; i++)
        {
            if (args[i] != AfterArgument) continue;
            return int.TryParse(args[i + 1], NumberStyles.None, CultureInfo.InvariantCulture, out var pid) && pid > 0
                ? pid : null;
        }
        return null;
    }

    /// <summary>A tab index 0-3 written as digits, or null.</summary>
    public static int? OpenTab(string? value) =>
        int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out var tab) && tab < TabCount
            ? tab : null;
}

/// <summary>The app's busy file (FOODOPT_BUSY_FILE): it exists while a
/// round generates, holding the app's pid. A file left by an app that
/// quit mid-round must never block the language for good, so the shell
/// clears it before each launch and counts it only while that pid lives.</summary>
public static class BusyMarker
{
    /// <summary>A round is generating: the file exists and the pid in it
    /// is alive (a file without a pid counts as busy).</summary>
    public static bool IsBusy(string path, Func<int, bool> alive)
    {
        var read = StateFiles.ReadShared(path);
        if (read == null) return false;
        return !int.TryParse(read.Text.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out var pid)
               || pid <= 0 || alive(pid);
    }

    /// <summary>Deletes a leftover file; never throws.</summary>
    public static void Clear(string path)
    {
        try { File.Delete(path); }
        catch (Exception) { }
    }

    /// <summary>Whether a process with this pid is running.</summary>
    public static bool IsAlive(int pid)
    {
        try
        {
            using var p = System.Diagnostics.Process.GetProcessById(pid);
            return !p.HasExited;
        }
        catch (Exception)
        {
            return false;
        }
    }
}
