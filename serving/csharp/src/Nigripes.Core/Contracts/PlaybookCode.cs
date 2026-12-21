namespace Nigripes.Core.Contracts;

/// <summary>
/// Deterministic 5-code Playbook signal emitted to Kaplan / 7P.
/// Precedence: HardVeto (5) / IntradayFastExitVeto (4) > OvernightSniperSc5 (1) > IntradayShadowSc4 (2) > Neutral (3).
/// </summary>
public enum PlaybookCode
{
    OvernightSniperSc5 = 1,
    IntradayShadowSc4 = 2,
    Neutral = 3,
    IntradayFastExitVeto = 4,
    HardVeto = 5,
}
