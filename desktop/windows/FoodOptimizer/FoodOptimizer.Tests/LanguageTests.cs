using System.Globalization;
using FoodOptimizer.Core;

namespace FoodOptimizer.Tests;

public class LanguageTests
{
    [Theory]
    [InlineData(null, "es-ES", "es")]
    [InlineData(null, "es-MX", "es")]
    [InlineData(null, "en-US", "en")]
    [InlineData(null, "fr-FR", "en")]
    [InlineData("en", "es-ES", "en")]
    [InlineData("en", "en-US", "en")]
    [InlineData("en", "fr-FR", "en")]
    [InlineData("es", "es-ES", "es")]
    [InlineData("es", "en-US", "es")]
    [InlineData("es", "fr-FR", "es")]
    [InlineData("fr", "fr-FR", "en")]
    [InlineData("fr", "es-ES", "es")]
    [InlineData("", "es-ES", "es")]
    [InlineData("ES", "en-US", "en")]
    public void Resolve_keeps_a_saved_choice_else_follows_the_display_language(string? saved, string culture, string expected)
    {
        Assert.Equal(expected, Language.Resolve(saved, CultureInfo.GetCultureInfo(culture)));
    }

    [Fact]
    public void Resolve_of_the_invariant_culture_is_english() =>
        Assert.Equal("en", Language.Resolve(null, CultureInfo.InvariantCulture));

    [Theory]
    [InlineData("es", "es-ES")]
    [InlineData("en", "en-US")]
    public void WebViewTag_is_the_webview_language(string lang, string tag) =>
        Assert.Equal(tag, Language.WebViewTag(lang));

    [Fact]
    public void Language_menu_ids_are_the_messages_ids()
    {
        Assert.Equal("menu.view.language", MenuIds.Language);
        Assert.Equal("menu.view.language.en", MenuIds.LanguageEn);
        Assert.Equal("menu.view.language.es", MenuIds.LanguageEs);
        Assert.Equal(MenuIds.LanguageEn, MenuIds.LanguageItem("en"));
        Assert.Equal(MenuIds.LanguageEs, MenuIds.LanguageItem("es"));
        Assert.Equal("en", MenuIds.LanguageOf(MenuIds.LanguageEn));
        Assert.Equal("es", MenuIds.LanguageOf(MenuIds.LanguageEs));
        Assert.Null(MenuIds.LanguageOf(MenuIds.Language));
        Assert.Null(MenuIds.LanguageOf(MenuIds.Bigger));
        foreach (var lang in new[] { "en", "es" })
        {
            var m = Messages.LoadEmbedded(lang);
            Assert.Equal("Language / Idioma", m.Text(MenuIds.Language));
            Assert.Equal("English", m.Text(MenuIds.LanguageEn));
            Assert.Equal("Español", m.Text(MenuIds.LanguageEs));
        }
    }

    [Theory]
    [InlineData(new string[0], null)]
    [InlineData(new[] { "--after", "4321" }, 4321)]
    [InlineData(new[] { "--after" }, null)]
    [InlineData(new[] { "--after", "abc" }, null)]
    [InlineData(new[] { "--after", "0" }, null)]
    [InlineData(new[] { "--after", "-5" }, null)]
    [InlineData(new[] { "--after", "99999999999" }, null)]
    [InlineData(new[] { "--before", "4321" }, null)]
    [InlineData(new[] { "x", "--after", "12" }, 12)]
    public void After_reads_the_pid_to_wait_for(string[] args, int? expected) =>
        Assert.Equal(expected, Relaunch.After(args));

    [Fact]
    public void Arguments_round_trip_through_After()
    {
        Assert.Equal(["--after", "4321"], Relaunch.Arguments(4321));
        Assert.Equal(4321, Relaunch.After(Relaunch.Arguments(4321)));
    }

    [Theory]
    [InlineData("0", 0)]
    [InlineData("3", 3)]
    [InlineData("4", null)]
    [InlineData("-1", null)]
    [InlineData("", null)]
    [InlineData(null, null)]
    [InlineData(" 1", null)]
    [InlineData("one", null)]
    public void OpenTab_is_a_tab_index_or_nothing(string? value, int? expected) =>
        Assert.Equal(expected, Relaunch.OpenTab(value));

    [Fact]
    public void Launcher_environment_names_the_language_and_the_busy_file()
    {
        var env = LauncherCommand.Environment("es", "/state/busy", null);
        Assert.Equal(new Dictionary<string, string>
        {
            ["FOODOPT_LANGUAGE"] = "es",
            ["FOODOPT_BUSY_FILE"] = "/state/busy",
        }, env);
        var reopened = LauncherCommand.Environment("en", "/state/busy", 2);
        Assert.Equal("en", reopened["FOODOPT_LANGUAGE"]);
        Assert.Equal("2", reopened["FOODOPT_OPEN_TAB"]);
        Assert.Equal("FOODOPT_OPEN_TAB", Relaunch.OpenTabVariable);
    }

    [Fact]
    public void A_leftover_busy_file_is_cleared_and_a_dead_pid_is_not_busy()
    {
        var dir = Directory.CreateTempSubdirectory("foodopt-busy-").FullName;
        try
        {
            var busy = Path.Combine(dir, StateFiles.Busy);
            Assert.False(BusyMarker.IsBusy(busy, _ => true));
            BusyMarker.Clear(busy);   // no file: nothing to do, no error

            File.WriteAllText(busy, "4321");
            Assert.True(BusyMarker.IsBusy(busy, pid => pid == 4321));
            // Left by an app that quit mid-round: its pid is gone.
            Assert.False(BusyMarker.IsBusy(busy, _ => false));
            BusyMarker.Clear(busy);
            Assert.False(File.Exists(busy));
            Assert.False(BusyMarker.IsBusy(busy, _ => true));

            // No pid in it: busy, to be safe.
            File.WriteAllText(busy, "");
            Assert.True(BusyMarker.IsBusy(busy, _ => false));
            File.WriteAllText(busy, "abc\n");
            Assert.True(BusyMarker.IsBusy(busy, _ => false));
            File.WriteAllText(busy, "4321\r\n");
            Assert.False(BusyMarker.IsBusy(busy, _ => false));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void IsAlive_knows_this_process_and_not_a_finished_one()
    {
        Assert.True(BusyMarker.IsAlive(Environment.ProcessId));
        Assert.False(BusyMarker.IsAlive(int.MaxValue));
    }

    [Fact]
    public void The_busy_file_is_in_the_state_folder()
    {
        var p = new UserPaths(Path.Combine("s", "t"), "p");
        Assert.Equal(Path.Combine("s", "t", StateFiles.Busy), p.BusyFile);
    }
}
