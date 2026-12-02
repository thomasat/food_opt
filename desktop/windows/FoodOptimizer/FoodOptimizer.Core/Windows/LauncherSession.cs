using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.Versioning;

namespace FoodOptimizer.Core.Windows;

/// <summary>The launcher could not be started (the message is Windows' reason).</summary>
public sealed class LauncherStartException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>One running launcher: hidden, in its own Job Object, with its
/// stdin held open as the lifeline (closing it asks the launcher to stop).
/// Its output is read and dropped so it never blocks on a full pipe.</summary>
[SupportedOSPlatform("windows")]
public sealed class LauncherSession : IDisposable
{
    readonly Process _process;
    readonly JobObject _job;
    readonly ShellLog _log;
    readonly Action<int> _onExited;
    int _lifelineClosed, _jobClosed;

    LauncherSession(Process process, JobObject job, ShellLog log, DateTime startedUtc, Action<int> onExited)
    {
        _process = process;
        _job = job;
        _log = log;
        _onExited = onExited;
        StartedUtc = startedUtc;
        ProcessId = process.Id;
    }

    public int ProcessId { get; }
    public DateTime StartedUtc { get; }

    /// <summary>Starts the launcher, with the shell's environment plus
    /// <paramref name="env"/>. <paramref name="onExited"/> gets its exit
    /// code once, on a thread-pool thread - also when it exits before this
    /// returns.</summary>
    public static LauncherSession Start(string python, IReadOnlyList<string> args,
                                        IReadOnlyDictionary<string, string> env, string workingDir, ShellLog log,
                                        Action<int> onExited)
    {
        var info = new ProcessStartInfo(python)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = workingDir,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (var a in args) info.ArgumentList.Add(a);
        foreach (var (name, value) in env) info.Environment[name] = value;

        JobObject job;
        try { job = new JobObject(); }
        catch (Win32Exception e) { throw new LauncherStartException(e.Message, e); }

        // The launcher starts with Process.Start and is assigned to its job right
        // after, not created suspended: python's own start-up takes tens of
        // milliseconds before it can start a child, a failed assign kills the
        // tree, so CREATE_SUSPENDED would add a hand-written CreateProcess with
        // its own stdin pipe for no measurable gain.
        var process = new Process { StartInfo = info, EnableRaisingEvents = true };
        var started = DateTime.UtcNow;
        try
        {
            process.Start();
        }
        catch (Exception e) when (e is Win32Exception or InvalidOperationException or IOException)
        {
            job.Dispose();
            process.Dispose();
            log.Write("launcher.start_failed", e.Message);
            throw new LauncherStartException(e.Message, e);
        }
        try
        {
            job.Assign(process);
        }
        catch (Win32Exception e)
        {
            try { process.Kill(entireProcessTree: true); } catch (Exception) { }
            job.Dispose();
            process.Dispose();
            log.Write("launcher.start_failed", e.Message);
            throw new LauncherStartException(e.Message, e);
        }

        var session = new LauncherSession(process, job, log, started, onExited);
        process.OutputDataReceived += (_, _) => { };
        process.ErrorDataReceived += (_, _) => { };
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        process.Exited += session.OnExited;
        log.Write("launcher.start", session.ProcessId.ToString(System.Globalization.CultureInfo.InvariantCulture));
        if (process.HasExited) ThreadPool.QueueUserWorkItem(_ => session.OnExited(process, EventArgs.Empty));
        return session;
    }

    int _exitRaised;

    void OnExited(object? sender, EventArgs e)
    {
        if (Interlocked.Exchange(ref _exitRaised, 1) == 1) return;
        int code;
        try { code = _process.ExitCode; }
        catch (InvalidOperationException) { code = -1; }
        _log.Write("launcher.exit", code.ToString(System.Globalization.CultureInfo.InvariantCulture));
        _onExited(code);
    }

    /// <summary>Closes the launcher's stdin; it stops the server and exits.</summary>
    public void CloseLifeline()
    {
        if (Interlocked.Exchange(ref _lifelineClosed, 1) == 1) return;
        try { _process.StandardInput.Close(); }
        catch (Exception) { }
    }

    public async Task<bool> WaitForExitAsync(TimeSpan timeout)
    {
        using var cts = new CancellationTokenSource(timeout);
        try
        {
            await _process.WaitForExitAsync(cts.Token).ConfigureAwait(false);
            return true;
        }
        catch (OperationCanceledException)
        {
            return _process.HasExited;
        }
    }

    /// <summary>Kills the launcher and everything it started.</summary>
    public void KillAll()
    {
        if (Interlocked.Exchange(ref _jobClosed, 1) == 1) return;
        _job.Dispose();
    }

    public void Dispose()
    {
        CloseLifeline();
        KillAll();
    }
}
