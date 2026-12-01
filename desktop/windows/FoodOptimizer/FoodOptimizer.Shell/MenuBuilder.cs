using FoodOptimizer.Core;

namespace FoodOptimizer.Shell;

/// <summary>The menu bar, built from menu_layout in messages.json. Items
/// show their first shortcut but own none: KeyRouter runs every shortcut,
/// so nothing fires twice. Language / Idioma is a submenu, its language
/// ticked; it is disabled while a round generates (<paramref name="busy"/>,
/// asked each time its menu opens).</summary>
static class MenuBuilder
{
    public static MenuStrip Build(Messages m, Action<string> execute, string language, Func<bool> busy)
    {
        var strip = new MenuStrip();
        foreach (var spec in m.MenuLayout)
        {
            var top = new ToolStripMenuItem(m.Text(spec.Id)) { Name = spec.Id };
            foreach (var id in spec.Items)
            {
                if (id == MenuSpec.Separator)
                {
                    top.DropDownItems.Add(new ToolStripSeparator());
                    continue;
                }
                if (id == MenuIds.Language)
                {
                    var languages = LanguageMenu(m, execute, language);
                    top.DropDownOpening += (_, _) => languages.Enabled = !busy();
                    top.DropDownItems.Add(languages);
                    continue;
                }
                var item = new ToolStripMenuItem(m.Text(id)) { Name = id };
                var keys = m.Keys(id);
                if (keys.Count > 0)
                {
                    item.ShortcutKeyDisplayString = keys[0];
                    item.ShowShortcutKeys = true;
                }
                item.Click += (_, _) => execute(id);
                top.DropDownItems.Add(item);
            }
            strip.Items.Add(top);
        }
        return strip;
    }

    static ToolStripMenuItem LanguageMenu(Messages m, Action<string> execute, string language)
    {
        var menu = new ToolStripMenuItem(m.Text(MenuIds.Language)) { Name = MenuIds.Language };
        foreach (var lang in new[] { Language.English, Language.Spanish })
        {
            var id = MenuIds.LanguageItem(lang);
            var item = new ToolStripMenuItem(m.Text(id)) { Name = id, Checked = lang == language };
            item.Click += (_, _) => execute(id);
            menu.DropDownItems.Add(item);
        }
        return menu;
    }
}
