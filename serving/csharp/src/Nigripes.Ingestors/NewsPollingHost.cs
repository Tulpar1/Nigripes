using Nigripes.Core.Contracts;
using Nigripes.Core.Engine;

namespace Nigripes.Ingestors;

/// <summary>
/// Concurrent scheduler polling all Layer A/B/C INewsSource feeds with light jitter
/// and forwarding raw items into NigripesEngine's bounded queue.
/// </summary>
public sealed class NewsPollingHost : IAsyncDisposable
{
    private readonly IReadOnlyList<INewsSource> _sources;
    private readonly NigripesEngine _engine;
    private readonly CancellationTokenSource _cts = new();
    private readonly List<Task> _tasks = [];

    public NewsPollingHost(IReadOnlyList<INewsSource> sources, NigripesEngine engine)
    {
        _sources = sources;
        _engine = engine;
    }

    public void Start()
    {
        foreach (var src in _sources)
            _tasks.Add(Task.Run(() => RunSourceLoopAsync(src, _cts.Token)));
    }

    private async Task RunSourceLoopAsync(INewsSource source, CancellationToken ct)
    {
        // Stagger initial burst slightly across feeds
        try
        {
            await Task.Delay(TimeSpan.FromMilliseconds(Random.Shared.Next(200, 2500)), ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return;
        }

        while (!ct.IsCancellationRequested)
        {
            try
            {
                var items = await source.PollAsync(ct).ConfigureAwait(false);
                foreach (var item in items)
                    _engine.Enqueue(item);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                break;
            }
            catch
            {
                // Individual feed failures must never stop the host
            }

            var jitter = TimeSpan.FromSeconds(Random.Shared.Next(0, 5));
            try
            {
                await Task.Delay(source.PollInterval + jitter, ct).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                break;
            }
        }
    }

    public async ValueTask DisposeAsync()
    {
        await _cts.CancelAsync().ConfigureAwait(false);
        try
        {
            await Task.WhenAll(_tasks).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Expected on shutdown
        }
        _cts.Dispose();
    }
}
