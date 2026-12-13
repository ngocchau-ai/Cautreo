# WS6 nps-core + guards  (crates: nps-core, cautreo-runtime context guard)
Goal: hash-chained ledger over `Store`, signatures via `Signer` (software key by default), output gate, context guard wired into the session, zero-block / frozen-neuron statistics.
Rule: NPS measures, scores, logs, gates. It never learns.
Gate: tamper test (flip one byte -> verify fails), overflow never truncates silently, all decisions unit-tested.
