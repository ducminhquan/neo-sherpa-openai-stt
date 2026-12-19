//! Fetch missing model files at start-up.

use std::path::Path;

use anyhow::{Context, Result, bail};
use tokio::io::AsyncWriteExt;

/// Make sure `path` exists, downloading it from `url` when it does not.
///
/// The file is written to `<path>.part` and renamed when complete, so an interrupted
/// download never leaves a truncated model behind.
pub async fn ensure_file(path: &Path, url: Option<&str>, allow_download: bool) -> Result<()> {
    if path.is_file() {
        return Ok(());
    }
    let Some(url) = url.filter(|_| allow_download) else {
        bail!(
            "missing file {} (set a `source` URL and `download = true`, or place it there)",
            path.display()
        );
    };
    if let Some(dir) = path.parent() {
        tokio::fs::create_dir_all(dir)
            .await
            .with_context(|| format!("cannot create {}", dir.display()))?;
    }
    tracing::info!(file = %path.display(), %url, "downloading");
    let part = part_path(path);
    let result = download(url, &part).await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&part).await;
    }
    result.with_context(|| format!("download of {url} failed"))?;
    tokio::fs::rename(&part, path)
        .await
        .with_context(|| format!("cannot move {} into place", part.display()))?;
    Ok(())
}

fn part_path(path: &Path) -> std::path::PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    path.with_file_name(name)
}

async fn download(url: &str, dest: &Path) -> Result<()> {
    let client = reqwest::Client::builder()
        .user_agent(concat!("neo-sherpa-openai-stt/", env!("CARGO_PKG_VERSION")))
        .build()?;
    let mut resp = client.get(url).send().await?.error_for_status()?;
    let mut file = tokio::fs::File::create(dest).await?;
    let mut bytes = 0u64;
    while let Some(chunk) = resp.chunk().await? {
        bytes += chunk.len() as u64;
        file.write_all(&chunk).await?;
    }
    file.flush().await?;
    if bytes == 0 {
        bail!("empty response");
    }
    tracing::info!(file = %dest.display(), bytes, "downloaded");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_file_sits_next_to_target() {
        assert_eq!(
            part_path(Path::new("/m/x/encoder.onnx")),
            Path::new("/m/x/encoder.onnx.part")
        );
    }

    #[tokio::test]
    async fn existing_file_needs_no_url() {
        let dir = std::env::temp_dir().join(format!("nsos-dl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.txt");
        std::fs::write(&f, "x").unwrap();
        ensure_file(&f, None, false).await.unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn missing_file_without_url_fails_with_its_name() {
        let err = ensure_file(Path::new("/nonexistent/m/tokens.txt"), None, true)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("/nonexistent/m/tokens.txt"), "{err}");
    }
}
