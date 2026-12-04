//! World dataset MCP tools: `world_synth` (generate synthetic or register folder) and `world_datasets`.

use folo_api::{RegisterWorldDataset, SyntheticWorldDataset, WorldDataset};
use folo_server::world::WorldEpisodeQuery;

use super::{check_limit, trim_vec_budget};
use crate::errors::{Error, invalid_arguments};
use crate::server::Inner;
use crate::tools::arguments::check_name;
use crate::tools::curate::not_supported;
use crate::tools::results::{Output, out, short};
use crate::types::*;

impl Inner {
    pub(crate) async fn world_synth(&self, a: WorldSynthArgs) -> Result<Output, Error> {
        match (a.env, a.path) {
            (Some(_), Some(_)) => {
                Err(invalid_arguments("give either `env` (synthetic) or `path` (register), not both"))
            }
            (None, None) => Err(invalid_arguments(
                "give `env` (with `name`) to generate synthetic episodes, or `path` to register an existing folder",
            )),
            (Some(env), None) => {
                if a.format.is_some() {
                    return Err(invalid_arguments("`format` is only valid with `path`"));
                }
                let Some(name) = a.name.filter(|s| !s.trim().is_empty()) else {
                    return Err(invalid_arguments("`name` is required when generating with `env`"));
                };
                check_name("name", &name)?;
                self.ensure_world_synth_proxy_confined().await?;
                let req = SyntheticWorldDataset {
                    name,
                    env,
                    episodes: a.episodes.unwrap_or(100),
                    steps: a.steps.unwrap_or(64),
                    resolution: a.resolution.unwrap_or(64),
                    val_fraction: a.val_fraction.unwrap_or(0.2),
                    seed: a.seed.unwrap_or(0),
                };
                let d = self.blocking(move |s| s.worlds()?.create_synthetic_dataset(req)).await?;
                let summary = format!(
                    "created {} ({}): env {}, {} ep ({} train / {} val), {}px",
                    short(&d.name, 40),
                    d.id,
                    d.env.as_deref().unwrap_or("custom"),
                    d.episodes,
                    d.splits.train,
                    d.splits.val,
                    d.resolution
                );
                out(&WorldSynthResult::from(d), summary)
            }
            (None, Some(path)) => {
                if a.episodes.is_some()
                    || a.steps.is_some()
                    || a.resolution.is_some()
                    || a.val_fraction.is_some()
                    || a.seed.is_some()
                {
                    return Err(invalid_arguments(
                        "`episodes`, `steps`, `resolution`, `val_fraction` and `seed` are only valid with `env`",
                    ));
                }
                if let Some(n) = &a.name {
                    check_name("name", n)?;
                }
                if self.confinement.active()
                    && self.confinement.has_non_local_proxy_url()
                    && let Some(proxy) = &self.proxy
                {
                    return Err(not_supported(
                        format!(
                            "world_synth with path and --confine is not available through remote server {}",
                            proxy.base()
                        ),
                        "run `folo mcp --confine` locally or without --confine",
                    ));
                }
                let resolved = self.resolve(path).await?;
                if self.confinement.active() {
                    let (c, p, is_mock) = (self.confinement.clone(), resolved.clone(), self.mock);
                    tokio::task::spawn_blocking(move || c.pre_register_world_local(&p, is_mock))
                        .await
                        .map_err(crate::tools::join)??;
                }
                let req = RegisterWorldDataset {
                    name: a.name,
                    path: folo_api::json::path(&resolved),
                    format: a.format.unwrap_or_default(),
                };
                let d = self.blocking(move |s| s.worlds()?.register_dataset(req)).await?;
                let summary = format!(
                    "registered {} ({}): {} ep ({} train / {} val), {}px",
                    short(&d.name, 40),
                    d.id,
                    d.episodes,
                    d.splits.train,
                    d.splits.val,
                    d.resolution
                );
                out(&WorldSynthResult::from(d), summary)
            }
        }
    }

    pub(crate) async fn world_datasets(&self, a: WorldDatasetsArgs) -> Result<Output, Error> {
        let limit = check_limit(a.limit)?;
        let offset = a.offset.unwrap_or(0);
        if a.envs {
            if a.dataset_id.is_some() || a.episodes || a.split.is_some() {
                return Err(invalid_arguments(
                    "`envs: true` cannot be combined with `dataset_id`, `episodes`, or `split`",
                ));
            }
            let envs = self.blocking(|s| s.worlds()?.list_envs()).await?;
            let names: Vec<&str> = envs.iter().map(|e| e.id.as_str()).collect();
            let total = envs.len() as u64;
            let summary = format!("{total} built-in world env(s): {}", names.join(", "));
            return out(
                &WorldDatasetsResult {
                    envs: Some(envs),
                    datasets: None,
                    dataset: None,
                    episodes: None,
                    total: Some(total),
                },
                summary,
            );
        }
        if a.episodes && a.dataset_id.is_none() {
            return Err(invalid_arguments("`episodes: true` requires `dataset_id`"));
        }
        if a.split.is_some() && !a.episodes {
            return Err(invalid_arguments("`split` requires `episodes: true`"));
        }
        if let Some(id) = a.dataset_id {
            self.ensure_world_dataset(&id).await?;
            if a.episodes {
                let q = WorldEpisodeQuery { split: a.split, offset, limit };
                let did = id.clone();
                let mut page = self.blocking(move |s| s.worlds()?.list_episodes(&did, &q)).await?;
                trim_vec_budget(&mut page.episodes);
                let summary = format!("{} of {} episodes of {id}", page.episodes.len(), page.total);
                return out(
                    &WorldDatasetsResult {
                        envs: None,
                        datasets: None,
                        dataset: None,
                        episodes: Some(page.episodes),
                        total: Some(page.total),
                    },
                    summary,
                );
            }
            let did = id.clone();
            let ds = self.blocking(move |s| s.worlds()?.get_dataset(&did)).await?;
            let summary = format!(
                "{} ({}): {} ep ({} train / {} val / {} test), {} frames, {}px",
                short(&ds.name, 40),
                ds.id,
                ds.episodes,
                ds.splits.train,
                ds.splits.val,
                ds.splits.test,
                ds.frames,
                ds.resolution
            );
            return out(
                &WorldDatasetsResult {
                    envs: None,
                    datasets: None,
                    dataset: Some(ds),
                    episodes: None,
                    total: None,
                },
                summary,
            );
        }
        let c = self.confinement.clone();
        let filtered = self.blocking(move |s| c.filter_world_datasets(s.worlds()?.list_datasets()?)).await?;
        let total = filtered.len() as u64;
        let skip = usize::try_from(offset).unwrap_or(usize::MAX);
        let mut items: Vec<WorldDataset> = filtered.into_iter().skip(skip).take(limit as usize).collect();
        trim_vec_budget(&mut items);
        let summary = format!("{} of {total} world dataset(s)", items.len());
        out(
            &WorldDatasetsResult {
                envs: None,
                datasets: Some(items),
                dataset: None,
                episodes: None,
                total: Some(total),
            },
            summary,
        )
    }
}
