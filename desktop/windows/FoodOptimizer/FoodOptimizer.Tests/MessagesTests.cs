using System.Text;
using FoodOptimizer.Core;

namespace FoodOptimizer.Tests;

public class MessagesTests
{
    static readonly Messages M = Messages.LoadEmbedded();

    static string Lf(byte[] bytes) => Encoding.UTF8.GetString(bytes).Replace("\r\n", "\n");

    [Fact]
    public void Embedded_messages_equal_the_shared_file()
    {
        var shared = File.ReadAllBytes(TestRepo.Path("desktop", "shared", "messages.json"));
        Assert.Equal(Lf(shared), Lf(Messages.EmbeddedBytes()));
    }

    [Fact]
    public void Text_returns_the_windows_text()
    {
        Assert.Equal("This PC is not supported", M.Text("error.unsupported.title"));
        Assert.Equal("Exit", M.Text("menu.app.quit"));
        Assert.Equal("OK", M.Text("dialog.ok"));
    }

    [Fact]
    public void Text_of_a_mac_only_entry_throws_naming_it()
    {
        var e = Assert.Throws<KeyNotFoundException>(() => M.Text("steps.download"));
        Assert.Contains("steps.download", e.Message);
        var absent = Assert.Throws<KeyNotFoundException>(() => M.Text("no.such.id"));
        Assert.Contains("no.such.id", absent.Message);
    }

    [Fact]
    public void Format_fills_placeholders()
    {
        Assert.Equal("Food Optimizer 0.9.0", M.Format("about.body", ("version", "0.9.0")));
        Assert.Throws<FormatException>(() => M.Format("about.body"));
    }

    [Fact]
    public void All_has_only_windows_texts()
    {
        Assert.False(M.All.ContainsKey("steps.note.first_run"));
        Assert.Equal("Try again", M.All["button.try_again"]);
        Assert.Equal("Exit", M.All["menu.app.quit"]);
    }

    [Fact]
    public void Menu_layout_is_file_view_help()
    {
        var layout = M.MenuLayout;
        Assert.Equal(["menu.file", "menu.view", "menu.help"], layout.Select(m => m.Id));
        Assert.Equal(["menu.file.open_projects", MenuSpec.Separator, "menu.app.quit"], layout[0].Items);
        Assert.Equal(["menu.view.bigger", "menu.view.smaller", "menu.view.actual", MenuSpec.Separator, "menu.view.language"], layout[1].Items);
        Assert.Equal(["menu.help.start_here", "menu.help.get_help", "menu.help.show_log", MenuSpec.Separator, "menu.app.about"], layout[2].Items);
    }

    [Fact]
    public void Keys_for_bigger_text()
    {
        Assert.Equal(["Ctrl+=", "Ctrl++", "Ctrl+Add"], M.Keys("menu.view.bigger"));
        Assert.Empty(M.Keys("menu.app.quit"));
    }

    static Messages FromJson(string json) =>
        Messages.Load(new MemoryStream(Encoding.UTF8.GetBytes(json)));

    [Fact]
    public void Absent_windows_text_is_the_mac_text()
    {
        var m = FromJson("""{"messages":[{"id":"a.b","text":{"mac":"Same"}}],"menus":[]}""");
        Assert.Equal("Same", m.Text("a.b"));
        Assert.Equal("Same", m.All["a.b"]);
    }

    [Fact]
    public void Null_windows_text_is_not_shown()
    {
        var m = FromJson("""{"messages":[{"id":"a.b","text":{"mac":"Same","windows":null}}],"menus":[]}""");
        Assert.Throws<KeyNotFoundException>(() => m.Text("a.b"));
        Assert.False(m.All.ContainsKey("a.b"));
    }

    [Fact]
    public void Load_reads_another_os()
    {
        using var s = new MemoryStream(Messages.EmbeddedBytes());
        var mac = Messages.Load(s, "mac");
        Assert.Equal("Quit Food Optimizer", mac.Text("menu.app.quit"));
    }

    static Messages Embedded(string os, string lang)
    {
        using var s = new MemoryStream(Messages.EmbeddedBytes());
        return Messages.Load(s, os, lang);
    }

    [Fact]
    public void Load_in_spanish_gives_the_spanish_windows_texts()
    {
        var es = Embedded("windows", "es");
        Assert.Equal("Archivo", es.Text("menu.file"));
        Assert.Equal("Ver", es.Text("menu.view"));
        Assert.Equal("Ayuda", es.Text("menu.help"));
        Assert.Equal("Salir", es.Text("menu.app.quit"));
        Assert.Equal("Language / Idioma", es.Text("menu.view.language"));
        Assert.Equal("Reintentar", es.All["button.try_again"]);
        // A Mac-only entry has no Spanish Windows text either.
        Assert.Throws<KeyNotFoundException>(() => es.Text("steps.download"));
        // The layout and the keys do not change with the language.
        Assert.Equal(M.MenuLayout.Select(m => (m.Id, string.Join(",", m.Items))),
                     es.MenuLayout.Select(m => (m.Id, string.Join(",", m.Items))));
        Assert.Equal(M.Keys("menu.view.bigger"), es.Keys("menu.view.bigger"));
        Assert.Equal(M.All.Keys.Order(), es.All.Keys.Order());
    }

    [Fact]
    public void Load_in_spanish_reads_the_spanish_mac_text_for_the_mac()
    {
        var es = Embedded("mac", "es");
        Assert.Equal("Visualización", es.Text("menu.view"));
        Assert.Equal("Salir de Food Optimizer", es.Text("menu.app.quit"));
    }

    [Fact]
    public void Load_in_english_is_unchanged()
    {
        var en = Embedded("windows", "en");
        Assert.Equal(M.All, en.All);
        Assert.Equal("File", en.Text("menu.file"));
        Assert.Equal(M.All, Messages.LoadEmbedded("en").All);
        Assert.Equal("Archivo", Messages.LoadEmbedded("es").Text("menu.file"));
    }

    static Messages FromJson(string json, string lang) =>
        Messages.Load(new MemoryStream(Encoding.UTF8.GetBytes(json)), "windows", lang);

    [Fact]
    public void Spanish_follows_the_same_rules_as_english()
    {
        const string json = """
            {"messages":[
              {"id":"a.same","text":{"mac":"Same","es":{"mac":"Igual"}}},
              {"id":"a.win","text":{"mac":"Mac","windows":"Win","es":{"mac":"Mac es","windows":"Win es"}}},
              {"id":"a.null","text":{"mac":"Mac","es":{"mac":"Mac es","windows":null}}},
              {"id":"a.none","text":{"mac":"No Spanish"}}
            ],"menus":[]}
            """;
        var es = FromJson(json, "es");
        Assert.Equal("Igual", es.Text("a.same"));
        Assert.Equal("Win es", es.Text("a.win"));
        Assert.False(es.All.ContainsKey("a.null"));
        Assert.False(es.All.ContainsKey("a.none"));
        var en = FromJson(json, "en");
        Assert.Equal("Same", en.Text("a.same"));
        Assert.Equal("Win", en.Text("a.win"));
        Assert.Equal("Mac", en.Text("a.null"));
        Assert.Equal("No Spanish", en.Text("a.none"));
    }
}
