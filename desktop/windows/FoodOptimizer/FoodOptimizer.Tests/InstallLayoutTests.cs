using FoodOptimizer.Core;

namespace FoodOptimizer.Tests;

public sealed class InstallLayoutTests : IDisposable
{
    readonly string _dir = Directory.CreateTempSubdirectory("foodopt-layout-").FullName;

    public void Dispose() => Directory.Delete(_dir, true);

    [Fact]
    public void Arguments_are_the_phase_2_contract()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "Windows paths");
        var layout = InstallLayout.FromExeDirectory(@"C:\Program Files\Food Optimizer");
        var paths = new UserPaths(@"C:\Users\José Müller\AppData\Local\FoodOptimizer", @"C:\Users\José Müller\FoodOptimizer");
        Assert.Equal(@"C:\Program Files\Food Optimizer\python\python.exe", layout.Python);
        Assert.Equal(
            [
                "-I", "-X", "utf8", "-B", "-m", "launcher",
                "--state-dir", @"C:\Users\José Müller\AppData\Local\FoodOptimizer",
                "--projects-dir", @"C:\Users\José Müller\FoodOptimizer",
                "--app", @"C:\Program Files\Food Optimizer\app\app.py",
                "--stdin-lifeline",
            ],
            LauncherCommand.Arguments(layout, paths));
        Assert.Equal(@"C:\Program Files\Food Optimizer\shared\pages", layout.PagesDir);
        Assert.Equal(@"C:\Program Files\Food Optimizer\Start Here.txt", layout.StartHere);
        Assert.Equal(@"C:\Users\José Müller\AppData\Local\FoodOptimizer\settings.json", paths.SettingsPath);
        Assert.Equal(@"C:\Users\José Müller\AppData\Local\FoodOptimizer\WebView2", paths.WebViewData);
        Assert.Equal(@"C:\Users\José Müller\AppData\Local\FoodOptimizer\launcher.log", paths.LauncherLog);
        Assert.Equal(@"C:\Users\José Müller\AppData\Local\FoodOptimizer\shell.log", paths.ShellLogPath);
    }

    /// Help › Start Here opens the file for the app's language: the
    /// installer puts both in the folder (build_env.START_HERE_FILES).
    [Fact]
    public void Start_here_follows_the_language()
    {
        var l = InstallLayout.FromExeDirectory(_dir);
        Assert.Equal(Path.Combine(_dir, "Start Here.txt"), l.StartHereFor("en"));
        Assert.Equal(Path.Combine(_dir, "Empieza aquí.txt"), l.StartHereFor("es"));
        Assert.Equal("Empieza aquí.txt", Path.GetFileName(l.StartHereFor("es")));
        Assert.Equal(l.StartHereFor("en"), l.StartHere);
        foreach (var other in new[] { "", "fr" })
            Assert.Equal(l.StartHereFor("en"), l.StartHereFor(other));
    }

    [Fact]
    public void Resolve_uses_the_overrides_when_set()
    {
        var env = new Dictionary<string, string?> { ["FOODOPT_STATE_DIR"] = "/s", ["FOODOPT_PROJECTS_DIR"] = "/p" };
        Assert.Equal(new UserPaths("/s", "/p"), UserPaths.Resolve(n => env.GetValueOrDefault(n), "/l", "/u"));

        var empty = new Dictionary<string, string?> { ["FOODOPT_STATE_DIR"] = "" };
        Assert.Equal(new UserPaths(Path.Combine("/l", "FoodOptimizer"), Path.Combine("/u", "FoodOptimizer")),
            UserPaths.Resolve(n => empty.GetValueOrDefault(n), "/l", "/u"));
    }

    /// The all-users installer writes {app}\all-users: that copy's shell
    /// holds the Global name every user's installer and shell can see.
    [Fact]
    public void All_users_marker_picks_the_global_name()
    {
        File.WriteAllText(Path.Combine(_dir, "all-users"), "all-users\n");
        var l = InstallLayout.FromExeDirectory(_dir);
        Assert.True(l.AllUsers);
        Assert.Equal(AppIdentity.RunningAllUsers, l.RunningMutex);
    }

    [Fact]
    public void No_marker_is_per_user()
    {
        var l = InstallLayout.FromExeDirectory(_dir);
        Assert.False(l.AllUsers);
        Assert.Equal(AppIdentity.RunningPerUser, l.RunningMutex);
        // A folder named all-users is not the marker either.
        Directory.CreateDirectory(Path.Combine(_dir, "all-users"));
        Assert.False(InstallLayout.FromExeDirectory(_dir).AllUsers);
    }

    [Fact]
    public void Missing_parts_are_listed()
    {
        var l = InstallLayout.FromExeDirectory(_dir);
        Assert.Equal(3, l.MissingForPage().Count);
        Assert.Equal([l.Python, l.LauncherMain, l.App], l.MissingForLaunch());

        Directory.CreateDirectory(l.PagesDir);
        foreach (var f in new[] { "status.html", "status.css" }) File.WriteAllText(Path.Combine(l.PagesDir, f), "");
        Assert.Equal([Path.Combine(l.PagesDir, "status.js")], l.MissingForPage());
        Assert.Equal(Path.Combine(l.PagesDir, "status.html"), l.StatusPage);

        foreach (var f in new[] { l.Python, l.LauncherMain, l.App })
        {
            Directory.CreateDirectory(Path.GetDirectoryName(f)!);
            File.WriteAllText(f, "");
        }
        Assert.Empty(l.MissingForLaunch());
    }
}
