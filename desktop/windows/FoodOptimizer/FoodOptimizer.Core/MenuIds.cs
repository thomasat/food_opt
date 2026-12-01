namespace FoodOptimizer.Core;

/// <summary>The menu and command ids: messages.json ids, so the label, the
/// shortcut keys and the command share one name.</summary>
public static class MenuIds
{
    public const string File = "menu.file", View = "menu.view", Help = "menu.help";

    public const string OpenProjects = "menu.file.open_projects", Quit = "menu.app.quit",
        Bigger = "menu.view.bigger", Smaller = "menu.view.smaller", Actual = "menu.view.actual",
        StartHere = "menu.help.start_here", GetHelp = "menu.help.get_help",
        ShowLog = "menu.help.show_log", About = "menu.app.about";

    /// <summary>View › Language / Idioma: a submenu with one item per language.</summary>
    public const string Language = "menu.view.language",
        LanguageEn = Language + "." + Core.Language.English,
        LanguageEs = Language + "." + Core.Language.Spanish;

    /// <summary>Every command the menus and shortcuts can run.</summary>
    public static readonly IReadOnlyList<string> Commands =
        [OpenProjects, Quit, Bigger, Smaller, Actual, StartHere, GetHelp, ShowLog, About, LanguageEn, LanguageEs];

    /// <summary>The Language submenu's item for a language.</summary>
    public static string LanguageItem(string lang) => Language + "." + lang;

    /// <summary>The language a Language submenu item picks, or null.</summary>
    public static string? LanguageOf(string id) =>
        id == LanguageEn ? Core.Language.English : id == LanguageEs ? Core.Language.Spanish : null;
}
