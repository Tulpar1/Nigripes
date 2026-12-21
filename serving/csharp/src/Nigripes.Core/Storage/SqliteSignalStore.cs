using Microsoft.Data.Sqlite;
using Nigripes.Core.Contracts;

namespace Nigripes.Core.Storage;

public sealed record SeenNewsRecord(
    string HashKey,
    string? ExternalId,
    string? Url,
    string TitleFolded,
    string TickerKey,
    bool IsKap,
    string DisclosureClass,
    float KapScore,
    DateTimeOffset PublishedUtc);

public sealed record RecentEmbeddingRecord(
    string TickerKey,
    string NewsHash,
    bool IsKap,
    string DisclosureClass,
    float KapScore,
    float[] Embedding,
    DateTimeOffset PublishedUtc);

/// <summary>
/// WAL-mode SQLite persistence for 48h exact dedup, 24h semantic embeddings,
/// Night Qwen-14B LLM score cache (prevents double-billing across restarts),
/// and full signal audit log.
/// </summary>
public sealed class SqliteSignalStore : IDisposable
{
    private readonly SqliteConnection _conn;
    private readonly Lock _gate = new();

    public SqliteSignalStore(string dbPath)
    {
        var dir = Path.GetDirectoryName(Path.GetFullPath(dbPath));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        _conn = new SqliteConnection($"Data Source={dbPath};Cache=Shared");
        _conn.Open();
        InitializeSchema();
    }

    private void InitializeSchema()
    {
        using var cmd = _conn.CreateCommand();
        cmd.CommandText = """
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;

            CREATE TABLE IF NOT EXISTS seen_news (
                hash_key TEXT PRIMARY KEY,
                external_id TEXT,
                url TEXT,
                title_norm TEXT NOT NULL,
                ticker_key TEXT NOT NULL,
                is_kap INTEGER NOT NULL,
                disclosure_class TEXT NOT NULL,
                kap_score REAL NOT NULL,
                published_utc TEXT NOT NULL,
                seen_utc TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_seen_bucket_ts ON seen_news(ticker_key, published_utc);
            CREATE INDEX IF NOT EXISTS idx_seen_ext_id ON seen_news(external_id);
            CREATE INDEX IF NOT EXISTS idx_seen_url ON seen_news(url);

            CREATE TABLE IF NOT EXISTS recent_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker_key TEXT NOT NULL,
                news_hash TEXT NOT NULL,
                is_kap INTEGER NOT NULL,
                disclosure_class TEXT NOT NULL,
                kap_score REAL NOT NULL,
                embedding_blob BLOB NOT NULL,
                published_utc TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_emb_bucket_ts ON recent_embeddings(ticker_key, published_utc);

            CREATE TABLE IF NOT EXISTS llm_score_cache (
                news_hash TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                dir REAL NOT NULL,
                surp REAL NOT NULL,
                mat REAL NOT NULL,
                cat REAL NOT NULL,
                priced REAL NOT NULL,
                conf REAL NOT NULL,
                impact_signed REAL NOT NULL,
                created_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS signal_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                channel TEXT NOT NULL,
                playbook_code INTEGER NOT NULL,
                is_shadow INTEGER NOT NULL,
                tech_p_up REAL NOT NULL,
                hybrid_p_up REAL NOT NULL,
                hybrid_p_down REAL NOT NULL,
                hybrid_p_up_std REAL NOT NULL,
                kap_score REAL NOT NULL,
                bedelli_pct REAL NOT NULL,
                reason TEXT NOT NULL,
                news_id TEXT NOT NULL,
                headline TEXT NOT NULL,
                created_utc TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_sig_ticker_ts ON signal_audit_log(ticker, created_utc);
            """;
        cmd.ExecuteNonQuery();
    }

    public bool ExistsExact(string hashKey, string? externalId, string? url, DateTimeOffset sinceUtc)
    {
        lock (_gate)
        {
            using var cmd = _conn.CreateCommand();
            cmd.CommandText = """
                SELECT 1 FROM seen_news
                WHERE seen_utc >= $since
                  AND (hash_key = $hash
                       OR ($ext IS NOT NULL AND $ext != '' AND external_id = $ext)
                       OR ($url IS NOT NULL AND $url != '' AND url = $url))
                LIMIT 1;
                """;
            cmd.Parameters.AddWithValue("$since", sinceUtc.ToString("O"));
            cmd.Parameters.AddWithValue("$hash", hashKey);
            cmd.Parameters.AddWithValue("$ext", (object?)externalId ?? DBNull.Value);
            cmd.Parameters.AddWithValue("$url", (object?)url ?? DBNull.Value);
            return cmd.ExecuteScalar() is not null;
        }
    }

    public List<SeenNewsRecord> GetRecentSeen(string tickerKey, DateTimeOffset sinceUtc, int limit = 250)
    {
        var results = new List<SeenNewsRecord>();
        lock (_gate)
        {
            using var cmd = _conn.CreateCommand();
            cmd.CommandText = """
                SELECT hash_key, external_id, url, title_norm, ticker_key, is_kap, disclosure_class, kap_score, published_utc
                FROM seen_news
                WHERE ticker_key = $bucket AND published_utc >= $since
                ORDER BY published_utc DESC
                LIMIT $limit;
                """;
            cmd.Parameters.AddWithValue("$bucket", tickerKey);
            cmd.Parameters.AddWithValue("$since", sinceUtc.ToString("O"));
            cmd.Parameters.AddWithValue("$limit", limit);

            using var r = cmd.ExecuteReader();
            while (r.Read())
            {
                results.Add(new SeenNewsRecord(
                    r.GetString(0),
                    r.IsDBNull(1) ? null : r.GetString(1),
                    r.IsDBNull(2) ? null : r.GetString(2),
                    r.GetString(3),
                    r.GetString(4),
                    r.GetInt32(5) != 0,
                    r.GetString(6),
                    r.GetFloat(7),
                    DateTimeOffset.Parse(r.GetString(8))));
            }
        }
        return results;
    }

    public void RecordSeen(SeenNewsRecord rec)
    {
        lock (_gate)
        {
            using var cmd = _conn.CreateCommand();
            cmd.CommandText = """
                INSERT OR REPLACE INTO seen_news
                (hash_key, external_id, url, title_norm, ticker_key, is_kap, disclosure_class, kap_score, published_utc, seen_utc)
                VALUES ($hash, $ext, $url, $title, $bucket, $kap, $dc, $ks, $pub, $seen);
                """;
            cmd.Parameters.AddWithValue("$hash", rec.HashKey);
            cmd.Parameters.AddWithValue("$ext", (object?)rec.ExternalId ?? DBNull.Value);
            cmd.Parameters.AddWithValue("$url", (object?)rec.Url ?? DBNull.Value);
            cmd.Parameters.AddWithValue("$title", rec.TitleFolded);
            cmd.Parameters.AddWithValue("$bucket", rec.TickerKey);
            cmd.Parameters.AddWithValue("$kap", rec.IsKap ? 1 : 0);
            cmd.Parameters.AddWithValue("$dc", rec.DisclosureClass);
            cmd.Parameters.AddWithValue("$ks", rec.KapScore);
            cmd.Parameters.AddWithValue("$pub", rec.PublishedUtc.ToString("O"));
            cmd.Parameters.AddWithValue("$seen", DateTimeOffset.UtcNow.ToString("O"));
            cmd.ExecuteNonQuery();
        }
    }

    public List<RecentEmbeddingRecord> GetRecentEmbeddings(string tickerKey, DateTimeOffset sinceUtc, int limit = 250)
    {
        var results = new List<RecentEmbeddingRecord>();
        lock (_gate)
        {
            using var cmd = _conn.CreateCommand();
            cmd.CommandText = """
                SELECT ticker_key, news_hash, is_kap, disclosure_class, kap_score, embedding_blob, published_utc
                FROM recent_embeddings
                WHERE ticker_key = $bucket AND published_utc >= $since
                ORDER BY published_utc DESC
                LIMIT $limit;
                """;
            cmd.Parameters.AddWithValue("$bucket", tickerKey);
            cmd.Parameters.AddWithValue("$since", sinceUtc.ToString("O"));
            cmd.Parameters.AddWithValue("$limit", limit);

            using var r = cmd.ExecuteReader();
            while (r.Read())
            {
                var blob = (byte[])r["embedding_blob"];
                var vec = new float[blob.Length / sizeof(float)];
                Buffer.BlockCopy(blob, 0, vec, 0, blob.Length);
                results.Add(new RecentEmbeddingRecord(
                    r.GetString(0),
                    r.GetString(1),
                    r.GetInt32(2) != 0,
                    r.GetString(3),
                    r.GetFloat(4),
                    vec,
                    DateTimeOffset.Parse(r.GetString(6))));
            }
        }
        return results;
    }

    public void RecordEmbedding(RecentEmbeddingRecord rec)
    {
        var blob = new byte[rec.Embedding.Length * sizeof(float)];
        Buffer.BlockCopy(rec.Embedding, 0, blob, 0, blob.Length);

        lock (_gate)
        {
            using var cmd = _conn.CreateCommand();
            cmd.CommandText = """
                INSERT INTO recent_embeddings
                (ticker_key, news_hash, is_kap, disclosure_class, kap_score, embedding_blob, published_utc)
                VALUES ($bucket, $hash, $kap, $dc, $ks, $blob, $pub);
                """;
            cmd.Parameters.AddWithValue("$bucket", rec.TickerKey);
            cmd.Parameters.AddWithValue("$hash", rec.NewsHash);
            cmd.Parameters.AddWithValue("$kap", rec.IsKap ? 1 : 0);
            cmd.Parameters.AddWithValue("$dc", rec.DisclosureClass);
            cmd.Parameters.AddWithValue("$ks", rec.KapScore);
            cmd.Parameters.AddWithValue("$blob", blob);
            cmd.Parameters.AddWithValue("$pub", rec.PublishedUtc.ToString("O"));
            cmd.ExecuteNonQuery();
        }
    }

    public LlmScoreResult? TryGetCachedLlmScore(string newsHash)
    {
        lock (_gate)
        {
            using var cmd = _conn.CreateCommand();
            cmd.CommandText = """
                SELECT model_name, dir, surp, mat, cat, priced, conf
                FROM llm_score_cache
                WHERE news_hash = $hash
                LIMIT 1;
                """;
            cmd.Parameters.AddWithValue("$hash", newsHash);
            using var r = cmd.ExecuteReader();
            if (!r.Read())
                return null;
            return new LlmScoreResult(
                Direction: r.GetFloat(1),
                Surprise: r.GetFloat(2),
                Materiality: r.GetFloat(3),
                IsCatalyst: r.GetFloat(4),
                PricedIn: r.GetFloat(5),
                Confidence: r.GetFloat(6),
                ModelName: r.GetString(0));
        }
    }

    public void SaveLlmScore(string newsHash, LlmScoreResult score)
    {
        lock (_gate)
        {
            using var cmd = _conn.CreateCommand();
            cmd.CommandText = """
                INSERT OR REPLACE INTO llm_score_cache
                (news_hash, model_name, dir, surp, mat, cat, priced, conf, impact_signed, created_utc)
                VALUES ($hash, $model, $dir, $surp, $mat, $cat, $priced, $conf, $imp, $ts);
                """;
            cmd.Parameters.AddWithValue("$hash", newsHash);
            cmd.Parameters.AddWithValue("$model", score.ModelName);
            cmd.Parameters.AddWithValue("$dir", score.Direction);
            cmd.Parameters.AddWithValue("$surp", score.Surprise);
            cmd.Parameters.AddWithValue("$mat", score.Materiality);
            cmd.Parameters.AddWithValue("$cat", score.IsCatalyst);
            cmd.Parameters.AddWithValue("$priced", score.PricedIn);
            cmd.Parameters.AddWithValue("$conf", score.Confidence);
            cmd.Parameters.AddWithValue("$imp", score.ImpactSigned);
            cmd.Parameters.AddWithValue("$ts", DateTimeOffset.UtcNow.ToString("O"));
            cmd.ExecuteNonQuery();
        }
    }

    public void LogSignal(TickerSignal sig)
    {
        lock (_gate)
        {
            using var cmd = _conn.CreateCommand();
            cmd.CommandText = """
                INSERT INTO signal_audit_log
                (ticker, channel, playbook_code, is_shadow, tech_p_up, hybrid_p_up, hybrid_p_down,
                 hybrid_p_up_std, kap_score, bedelli_pct, reason, news_id, headline, created_utc)
                VALUES ($ticker, $ch, $code, $shadow, $tpu, $hpu, $hpd, $std, $ks, $bed, $reason, $nid, $hl, $ts);
                """;
            cmd.Parameters.AddWithValue("$ticker", sig.Ticker);
            cmd.Parameters.AddWithValue("$ch", sig.Channel.ToString());
            cmd.Parameters.AddWithValue("$code", (int)sig.Code);
            cmd.Parameters.AddWithValue("$shadow", sig.IsShadowOnly ? 1 : 0);
            cmd.Parameters.AddWithValue("$tpu", sig.TechPUp);
            cmd.Parameters.AddWithValue("$hpu", sig.HybridPUp);
            cmd.Parameters.AddWithValue("$hpd", sig.HybridPDown);
            cmd.Parameters.AddWithValue("$std", sig.HybridPUpStd);
            cmd.Parameters.AddWithValue("$ks", sig.KapSignalScore);
            cmd.Parameters.AddWithValue("$bed", sig.KapBedelliPct);
            cmd.Parameters.AddWithValue("$reason", sig.Reason);
            cmd.Parameters.AddWithValue("$nid", sig.NewsId);
            cmd.Parameters.AddWithValue("$hl", sig.Headline);
            cmd.Parameters.AddWithValue("$ts", sig.GeneratedAtUtc.ToString("O"));
            cmd.ExecuteNonQuery();
        }
    }

    public void PruneOlderThan(DateTimeOffset cutoffUtc)
    {
        lock (_gate)
        {
            using var cmd = _conn.CreateCommand();
            cmd.CommandText = """
                DELETE FROM seen_news WHERE seen_utc < $cutoff;
                DELETE FROM recent_embeddings WHERE published_utc < $cutoff;
                """;
            cmd.Parameters.AddWithValue("$cutoff", cutoffUtc.ToString("O"));
            cmd.ExecuteNonQuery();
        }
    }

    public void Dispose()
    {
        _conn.Dispose();
    }
}
