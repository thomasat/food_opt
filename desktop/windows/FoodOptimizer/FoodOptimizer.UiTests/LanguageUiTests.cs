using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Windows.Automation;
using FoodOptimizer.Core;

namespace FoodOptimizer.UiTests;

/// <summary>View › Language / Idioma and the app's language link: a switch
/// saves the language and restarts the app in it, in a new window.</summary>
public class LanguageUiTests
{
    const string LanguageMenu = "Language / Idioma";
    static readonly TimeSpan Five = TimeSpan.FromSeconds(5);
    static readonly TimeSpan Ten = TimeSpan.FromSeconds(10);
    static readonly TimeSpan Sixty = TimeSpan.FromSeconds(60);

    static ShellApp Loaded([CallerMemberName] string test = "")
    {
        var app = ShellApp.Launch(ShellRun.Fresh(test));
        app.WaitFor(ControlType.Edit, "Type here", ShellApp.Load);
        return app;
    }

    static bool Logged(ShellApp app, string line, TimeSpan timeout) =>
        Uia.WaitUntil(() => app.Log().Any(l => l.Contains(line, StringComparison.Ordinal)), timeout);

    /// <summary>The window <paramref name="old"/> started when it switched:
    /// <paramref name="old"/> exits and a new FoodOptimizer.exe from the
    /// stage opens a window, within 60 s.</summary>
    static async Task<ShellApp> Relaunched(ShellApp old)
    {
        var sw = Stopwatch.StartNew();
        Process? next = null;
        Assert.True(Uia.WaitUntil(() => (next = ShellApp.StageShells(old.Stage).FirstOrDefault(p => p.Id != old.Process.Id)) != null,
            Sixty, 100), "no new Food Optimizer started; " + string.Join("\n", old.Log()));
        Assert.True(await old.WaitForExitAsync(Sixty - sw.Elapsed), "the old window never closed");
        var app = ShellApp.Adopt(old.Run, next!, Sixty - sw.Elapsed);
        Assert.True(Uia.WaitUntil(() => app.MenuBarItems().Count == 3, Sixty - sw.Elapsed), "no menu bar");
        Uia.Record("language_relaunch_seconds", sw.Elapsed.TotalSeconds.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture));
        return app;
    }

    /// <summary>What the app was given, as the probe page shows it.</summary>
    static void AssertPassedOn(ShellApp app, string language, string tab)
    {
        var want = $"shell language: {language}, open tab: {tab}, busy file: set";
        Uia.WaitFor(app.Window, ControlType.Text, want, ShellApp.Load);
    }

    static bool? IsChecked(AutomationElement e) =>
        e.TryGetCurrentPattern(TogglePattern.Pattern, out var p) ? ((TogglePattern)p).Current.ToggleState == ToggleState.On : null;

    static void AssertTicked(IReadOnlyList<AutomationElement> items, string ticked)
    {
        Assert.Equal(["English", "Español"], items.Select(Uia.NameOf));
        foreach (var item in items)
        {
            var on = IsChecked(item);
            Uia.Record("language_tick " + Uia.NameOf(item), on?.ToString() ?? "no toggle");
            if (on != null) Assert.Equal(Uia.NameOf(item) == ticked, on);
        }
    }

    [Fact]
    public async Task Menu_switch_relaunches_in_spanish()
    {
        using var app = Loaded();
        Assert.Equal(["File", "View", "Help"], app.MenuBarItems());
        AssertPassedOn(app, "en", "none");
        var items = app.OpenSubMenu("View", LanguageMenu);
        AssertTicked(items, "English");
        Uia.Invoke(items.First(i => Uia.NameOf(i) == "Español"));

        using var es = await Relaunched(app);
        Assert.Equal(["Archivo", "Ver", "Ayuda"], es.MenuBarItems());
        Assert.Equal("es", (string?)es.Settings()["language"]);
        Assert.True(Logged(es, "relaunch.after " + app.Process.Id, Five), string.Join("\n", es.Log()));
        // The menu reopens the tab the page's language link names (2 on the probe page).
        Assert.Contains(app.Log(), l => l.EndsWith(" language.switch es 2", StringComparison.Ordinal));
        AssertPassedOn(es, "es", "2");

        // And back, from the Spanish menu.
        var esItems = es.OpenSubMenu("Ver", LanguageMenu);
        AssertTicked(esItems, "Español");
        Uia.Invoke(esItems.First(i => Uia.NameOf(i) == "English"));
        using var en = await Relaunched(es);
        Assert.Equal(["File", "View", "Help"], en.MenuBarItems());
        Assert.Equal("en", (string?)en.Settings()["language"]);
        AssertPassedOn(en, "en", "2");
    }

    [Fact]
    public async Task Busy_file_disables_menu_item()
    {
        using var app = Loaded();
        var busy = Path.Combine(app.StateDir, StateFiles.Busy);
        File.WriteAllText(busy, "");
        try
        {
            var item = app.OpenMenu("View").First(i => Uia.NameOf(i) == LanguageMenu);
            Assert.False(item.Current.IsEnabled, "Language / Idioma is enabled while a round generates");
            app.CloseMenus();

            // The link is ignored too, and nothing restarts.
            Uia.Invoke(app.WaitFor(ControlType.Hyperlink, "Language link", Ten));
            Assert.True(Logged(app, "language.busy es", Five), string.Join("\n", app.Log()));
            await Task.Delay(2000);
            Assert.False(app.Process.HasExited);
            Assert.Single(ShellApp.StageShells(app.Stage));
            Assert.Null(app.Settings()["language"]);
        }
        finally
        {
            File.Delete(busy);
        }
        var again = app.OpenMenu("View").First(i => Uia.NameOf(i) == LanguageMenu);
        Assert.True(again.Current.IsEnabled, "Language / Idioma stays disabled once the round is done");
        app.CloseMenus();

        // A file left by an app that quit mid-round (its pid gone) blocks nothing.
        File.WriteAllText(busy, int.MaxValue.ToString(System.Globalization.CultureInfo.InvariantCulture));
        try
        {
            var left = app.OpenMenu("View").First(i => Uia.NameOf(i) == LanguageMenu);
            Assert.True(left.Current.IsEnabled, "a leftover busy file disables Language / Idioma");
            app.CloseMenus();
        }
        finally
        {
            File.Delete(busy);
        }
    }

    /// <summary>The real app's link is a markdown link: it asks for a new
    /// window, which the shell turns into the switch.</summary>
    [Fact]
    public async Task Link_switches_language()
    {
        using var app = Loaded();
        Uia.Invoke(app.WaitFor(ControlType.Hyperlink, "Language link", Ten));
        using var es = await Relaunched(app);
        Assert.Equal(["Archivo", "Ver", "Ayuda"], es.MenuBarItems());
        Assert.Contains(app.Log(), l => l.EndsWith(" language.link es 2", StringComparison.Ordinal));
        Assert.DoesNotContain(app.Log(), l => l.Contains("window.blocked", StringComparison.Ordinal));
        AssertPassedOn(es, "es", "2");
    }

    /// <summary>A same-window navigation to the switch address is a switch
    /// too, and never loads.</summary>
    [Fact]
    public async Task Navigation_to_the_switch_address_relaunches()
    {
        using var app = Loaded();
        Uia.Invoke(app.WaitFor(ControlType.Hyperlink, "Same window language link", Ten));
        using var es = await Relaunched(app);
        Assert.Equal(["Archivo", "Ver", "Ayuda"], es.MenuBarItems());
        Assert.Contains(app.Log(), l => l.EndsWith(" language.link es 1", StringComparison.Ordinal));
        Assert.DoesNotContain(app.Log(), l => l.Contains("nav.blocked", StringComparison.Ordinal));
        AssertPassedOn(es, "es", "1");
    }

    /// <summary>A saved language wins over the display language (the VM's
    /// is English), and the steps page is in it from its first frame.</summary>
    [Fact]
    public void A_saved_language_opens_in_it()
    {
        using var app = ShellApp.Launch(ShellRun.Fresh() with { SettingsJson = """{"language":"es"}""" });
        Assert.Equal(["Archivo", "Ver", "Ayuda"], app.MenuBarItems());
        app.WaitFor(ControlType.Edit, "Type here", ShellApp.Load);
        AssertPassedOn(app, "es", "none");
        Assert.True(Logged(app, " language es", Five), string.Join("\n", app.Log()));
    }
}

/// <summary>The real app's language link and tab (stage_layout.ps1 -App real).</summary>
[Trait("Category", "RealApp")]
public class LanguageRealAppTests
{
    static readonly TimeSpan Load = TimeSpan.FromSeconds(180);

    static bool IsSelected(AutomationElement e) =>
        e.TryGetCurrentPattern(SelectionItemPattern.Pattern, out var p) && ((SelectionItemPattern)p).Current.IsSelected;

    [Fact]
    public async Task Relaunch_restores_tab()
    {
        using var app = ShellApp.Launch(ShellRun.Fresh());
        // The yogurt pilot lands on 4 · Review; the switch must bring back 3 · Results.
        Uia.Invoke(app.WaitFor(ControlType.Button, "Try the yogurt pilot", Load));
        var results = app.WaitFor(ControlType.TabItem, "3 · Results", Load);
        ((SelectionItemPattern)results.GetCurrentPattern(SelectionItemPattern.Pattern)).Select();
        Assert.True(Uia.WaitUntil(() => IsSelected(app.WaitFor(ControlType.TabItem, "3 · Results", TimeSpan.FromSeconds(10))),
            TimeSpan.FromSeconds(20)), "3 · Results never selected");
        // The link's tab is redrawn only after the app's rerun (its UIA value stays stale, so it cannot be polled).
        Thread.Sleep(5000);
        Uia.Invoke(app.WaitFor(ControlType.Hyperlink, "Español", TimeSpan.FromSeconds(20)));

        Process? next = null;
        Assert.True(Uia.WaitUntil(() => (next = ShellApp.StageShells(app.Stage).FirstOrDefault(p => p.Id != app.Process.Id)) != null,
            TimeSpan.FromSeconds(60), 100), "no new Food Optimizer started");
        Assert.True(await app.WaitForExitAsync(TimeSpan.FromSeconds(60)));
        using var es = ShellApp.Adopt(app.Run, next!, TimeSpan.FromSeconds(60));
        Assert.Equal(["Archivo", "Ver", "Ayuda"], es.MenuBarItems());
        Assert.True(Uia.WaitUntil(() => Uia.Find(es.Window, ControlType.TabItem, "3 · Resultados") is { } tab && IsSelected(tab),
            Load, 1000), "3 · Resultados is not the tab showing");
        Uia.WaitFor(es.Window, ControlType.Hyperlink, "English", TimeSpan.FromSeconds(10));
    }
}
