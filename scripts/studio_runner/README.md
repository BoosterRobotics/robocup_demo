# Studio runner

The [deployment helper](../deploy_sim_agent.py) looks for the launcher in the
installed Studio scripts before using the bundled fallback. A source-only
distribution omits that fallback. Use the matching runner from your authorized
Studio installation. The host source directory must contain `agent_common/`,
`football_player_runner/` and `football_team_runner/` from the same release.

See [Studio deployment](../../README.md#booster-studio-5v5) and the
[distribution notes](../../docs/THIRD_PARTY.md). Neither the offline examples nor
the native K1 source launch use this runner.
