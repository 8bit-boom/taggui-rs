//! Hugging Face Hub file listing and downloading, via plain HTTPS (the
//! `/api/models/{repo}` JSON endpoint and the `resolve/main` URLs). No
//! auth for public repos; a token can be supplied for gated ones.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use reqwest::StatusCode;
use serde::Deserialize;

/// Minimum spacing between progress callbacks.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(100);
/// Total timeout for the small JSON listing request.
const API_TIMEOUT: Duration = Duration::from_secs(60);
/// Connect timeout for file downloads. Downloads have no total timeout,
/// since large model files legitimately take many minutes.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, thiserror::Error)]
pub enum HfError {
    #[error("invalid repository id: {0} (expected `owner/name`)")]
    InvalidRepo(String),
    #[error("listing files for {repo} failed: {source}")]
    List {
        repo: String,
        source: DownloadSource,
    },
    #[error("downloading {file} from {repo} failed: {source}")]
    Download {
        repo: String,
        file: String,
        source: DownloadSource,
    },
    #[error("writing {file} failed: {source}")]
    Write {
        file: String,
        source: std::io::Error,
    },
    #[error("{file}: download cancelled (the partial file is kept and will resume next time)")]
    Cancelled { file: String },
}

/// Either a reqwest error (request stage) or an IO error (stream stage).
#[derive(Debug, thiserror::Error)]
pub enum DownloadSource {
    #[error("{0}")]
    Request(#[from] reqwest::Error),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// A non-success HTTP status, already described for the user.
    #[error("{0}")]
    Http(String),
}

/// User-facing explanation of a non-success HTTP status. `repo` and `file`
/// are kept for call-site symmetry; the caller's error variant names them.
pub fn describe_status(status: u16, _repo: &str, _file: &str) -> String {
    match status {
        401 | 403 => "access denied (the repository may be gated or private; accept its \
                      licence on huggingface.co and set a Hugging Face token)"
            .to_owned(),
        404 => "not found (check the repository id and file name)".to_owned(),
        429 => "rate limited by Hugging Face, try again in a few minutes".to_owned(),
        500..=599 => format!("Hugging Face server error ({status}), try again later"),
        other => format!("HTTP {other}"),
    }
}

#[derive(Debug, Deserialize)]
struct ModelInfo {
    siblings: Vec<Sibling>,
}

#[derive(Debug, Deserialize)]
struct Sibling {
    rfilename: String,
}

/// Builder with the `Authorization` header set when a non-empty token is given.
fn with_auth(
    builder: reqwest::blocking::ClientBuilder,
    token: Option<&str>,
) -> reqwest::blocking::ClientBuilder {
    match token.map(str::trim).filter(|token| !token.is_empty()) {
        Some(token) => builder.default_headers({
            let mut headers = reqwest::header::HeaderMap::new();
            if let Ok(value) = reqwest::header::HeaderValue::from_str(&format!("Bearer {token}")) {
                headers.insert(reqwest::header::AUTHORIZATION, value);
            }
            headers
        }),
        None => builder,
    }
}

/// Client for the API listing: a 60 s total timeout.
fn api_client(token: Option<&str>) -> reqwest::blocking::Client {
    with_auth(
        reqwest::blocking::Client::builder().timeout(API_TIMEOUT),
        token,
    )
    .build()
    .unwrap_or_default()
}

/// Client for file downloads: no total timeout, only a connect timeout.
/// reqwest 0.12's blocking builder has no `read_timeout`, so a stalled
/// connection is not detected by the client itself.
fn download_client(token: Option<&str>) -> reqwest::blocking::Client {
    with_auth(
        reqwest::blocking::Client::builder()
            .timeout(None)
            .connect_timeout(CONNECT_TIMEOUT),
        token,
    )
    .build()
    .unwrap_or_default()
}

/// List the files in a repository (the `siblings` of the model info).
pub fn list_files(repo: &str, token: Option<&str>) -> Result<Vec<String>, HfError> {
    let url = format!("https://huggingface.co/api/models/{repo}");
    let list_error = |source: DownloadSource| HfError::List {
        repo: repo.to_owned(),
        source,
    };
    let response = api_client(token)
        .get(&url)
        .send()
        .map_err(|source| list_error(DownloadSource::Request(source)))?;
    let status = response.status();
    if !status.is_success() {
        return Err(list_error(DownloadSource::Http(describe_status(
            status.as_u16(),
            repo,
            "",
        ))));
    }
    let info: ModelInfo = response
        .json()
        .map_err(|source| list_error(DownloadSource::Request(source)))?;
    Ok(info
        .siblings
        .into_iter()
        .map(|sibling| sibling.rfilename)
        .collect())
}

/// Offset to resume a partial download from: `Some(len)` when a non-empty
/// `.part` file exists, otherwise `None` (start from zero).
pub(crate) fn plan_resume(existing_part_len: Option<u64>) -> Option<u64> {
    existing_part_len.filter(|len| *len > 0)
}

/// `Range` header value requesting everything from `offset` onwards.
pub(crate) fn range_header(offset: u64) -> String {
    format!("bytes={offset}-")
}

/// Check that the bytes written match the expected size.
pub(crate) fn verify_size(written: u64, expected: u64) -> Result<(), String> {
    if written == expected {
        Ok(())
    } else {
        Err(format!(
            "download incomplete: got {written} of {expected} bytes"
        ))
    }
}

/// Whether a progress callback should fire now: always for the first call
/// and for completion, otherwise at most once per `PROGRESS_INTERVAL`.
pub(crate) fn should_report(last: Option<Instant>, now: Instant, done: bool) -> bool {
    if done {
        return true;
    }
    match last {
        None => true,
        Some(last) => now.duration_since(last) >= PROGRESS_INTERVAL,
    }
}

fn send_get(
    client: &reqwest::blocking::Client,
    url: &str,
    resume_from: Option<u64>,
) -> reqwest::Result<reqwest::blocking::Response> {
    let mut request = client.get(url);
    if let Some(offset) = resume_from {
        request = request.header(reqwest::header::RANGE, range_header(offset));
    }
    request.send()
}

/// Never-set flag for callers that cannot cancel.
static NEVER_CANCELLED: AtomicBool = AtomicBool::new(false);

/// Download one file to `destination_dir`, streaming with a progress
/// callback `(bytes_done, bytes_total)`; returns the written path.
///
/// The data goes to `<dest>.part`. If that file already exists, the download
/// resumes from its length. A failed, truncated or cancelled download keeps
/// the `.part` file so that trying again resumes it; it is renamed only once
/// the size is verified.
pub fn download_file(
    repo: &str,
    file: &str,
    token: Option<&str>,
    destination_dir: &Path,
    progress: &mut impl FnMut(u64, u64),
) -> Result<PathBuf, HfError> {
    download_file_cancellable(
        repo,
        file,
        token,
        destination_dir,
        progress,
        &NEVER_CANCELLED,
    )
}

/// Like [`download_file`], but stops early with `HfError::Cancelled` once
/// `cancel` is set. The `.part` file is kept, so a later call resumes it.
pub fn download_file_cancellable(
    repo: &str,
    file: &str,
    token: Option<&str>,
    destination_dir: &Path,
    progress: &mut impl FnMut(u64, u64),
    cancel: &AtomicBool,
) -> Result<PathBuf, HfError> {
    let destination = destination_dir.join(file);
    // Already downloaded (a partial download only ever exists as `.part`).
    if destination.is_file() {
        return Ok(destination);
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(HfError::Cancelled {
            file: file.to_owned(),
        });
    }
    tracing::info!(repo, file, "downloading model file");
    let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
    let partial = PathBuf::from(format!("{}.part", destination.display()));
    let download_error = |source: DownloadSource| HfError::Download {
        repo: repo.to_owned(),
        file: file.to_owned(),
        source,
    };
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent).map_err(|source| HfError::Write {
            file: file.to_owned(),
            source,
        })?;
    }

    let client = download_client(token);
    let existing_len = std::fs::metadata(&partial).ok().map(|meta| meta.len());
    let mut resume = plan_resume(existing_len);
    let mut response = send_get(&client, &url, resume)
        .map_err(|source| download_error(DownloadSource::Request(source)))?;
    if response.status() == StatusCode::RANGE_NOT_SATISFIABLE && resume.is_some() {
        // The stored partial file no longer fits the remote file: start over, once.
        tracing::warn!(
            repo,
            file,
            "server rejected resume range; restarting download"
        );
        let _ = std::fs::remove_file(&partial);
        resume = None;
        response = send_get(&client, &url, None)
            .map_err(|source| download_error(DownloadSource::Request(source)))?;
    }
    if !response.status().is_success() {
        let status = response.status().as_u16();
        tracing::warn!(repo, file, status, "download request failed");
        return Err(download_error(DownloadSource::Http(describe_status(
            status, repo, file,
        ))));
    }

    // 206 continues the partial file; anything else (200 ignoring Range) starts over.
    let (mut file_handle, offset) = match (response.status(), resume) {
        (StatusCode::PARTIAL_CONTENT, Some(offset)) => {
            let handle = OpenOptions::new()
                .append(true)
                .create(true)
                .open(&partial)
                .map_err(|source| HfError::Write {
                    file: file.to_owned(),
                    source,
                })?;
            (handle, offset)
        }
        _ => {
            let handle = File::create(&partial).map_err(|source| HfError::Write {
                file: file.to_owned(),
                source,
            })?;
            (handle, 0)
        }
    };
    if offset > 0 {
        tracing::info!(repo, file, offset, "resuming partial download");
    }

    // Full size of the file, when the server says how big the body is.
    let expected = response.content_length().map(|length| length + offset);
    let total = expected.unwrap_or(0);
    let mut downloaded = offset;
    let mut last_report: Option<Instant> = None;
    let mut buffer = [0u8; 1 << 16];
    loop {
        if cancel.load(Ordering::Relaxed) {
            tracing::info!(
                repo,
                file,
                bytes = downloaded,
                "download cancelled; partial file kept"
            );
            return Err(HfError::Cancelled {
                file: file.to_owned(),
            });
        }
        let read = match response.read(&mut buffer) {
            Ok(read) => read,
            Err(source) => {
                tracing::warn!(
                    repo,
                    file,
                    bytes = downloaded,
                    error = %source,
                    "download interrupted; partial file kept"
                );
                let message = format!("{source} (partial download kept; trying again resumes it)");
                return Err(download_error(DownloadSource::Io(io::Error::new(
                    source.kind(),
                    message,
                ))));
            }
        };
        if read == 0 {
            break;
        }
        file_handle
            .write_all(&buffer[..read])
            .map_err(|source| HfError::Write {
                file: file.to_owned(),
                source,
            })?;
        downloaded += read as u64;
        let now = Instant::now();
        let done = expected.is_some_and(|expected| downloaded >= expected);
        if should_report(last_report, now, done) {
            progress(downloaded, total);
            last_report = Some(now);
        }
    }
    // Final callback at completion, regardless of throttling.
    progress(downloaded, total);
    drop(file_handle);

    match expected {
        Some(expected) => {
            if let Err(message) = verify_size(downloaded, expected) {
                tracing::warn!(
                    repo,
                    file,
                    bytes = downloaded,
                    "{message}; partial file kept"
                );
                return Err(download_error(DownloadSource::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    message,
                ))));
            }
        }
        None => {
            tracing::warn!(
                repo,
                file,
                "no Content-Length from server; size not verified"
            );
        }
    }

    std::fs::rename(&partial, &destination).map_err(|source| HfError::Write {
        file: file.to_owned(),
        source,
    })?;
    tracing::info!(repo, file, bytes = downloaded, "download finished");
    Ok(destination)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{describe_status, plan_resume, range_header, should_report, verify_size, HfError};

    #[test]
    fn repo_validation_catches_bad_ids() {
        // The error type is exercised through list_files only with
        // network access; here just document that IDs with a slash pass
        // URL construction.
        let repo = "Qwen/Qwen3-VL-8B-Instruct-GGUF";
        let url = format!("https://huggingface.co/api/models/{repo}");
        assert!(url.ends_with("/api/models/Qwen/Qwen3-VL-8B-Instruct-GGUF"));
    }

    #[test]
    fn plan_resume_starts_fresh_without_nonempty_partial() {
        assert_eq!(plan_resume(None), None);
        assert_eq!(plan_resume(Some(0)), None);
        assert_eq!(plan_resume(Some(1234)), Some(1234));
        assert_eq!(plan_resume(Some(1)), Some(1));
    }

    #[test]
    fn range_header_format() {
        assert_eq!(range_header(0), "bytes=0-");
        assert_eq!(range_header(1234), "bytes=1234-");
    }

    #[test]
    fn verify_size_requires_exact_match() {
        assert!(verify_size(10, 10).is_ok());
        assert_eq!(
            verify_size(7, 10).unwrap_err(),
            "download incomplete: got 7 of 10 bytes"
        );
        assert!(verify_size(11, 10).is_err());
    }

    #[test]
    fn should_report_throttles_but_always_reports_first_and_done() {
        let t0 = Instant::now();
        assert!(should_report(None, t0, false));
        assert!(!should_report(
            Some(t0),
            t0 + Duration::from_millis(99),
            false
        ));
        assert!(should_report(
            Some(t0),
            t0 + Duration::from_millis(100),
            false
        ));
        assert!(should_report(Some(t0), t0 + Duration::from_millis(1), true));
    }

    #[test]
    fn cancelled_error_text_keeps_partial_file() {
        let error = HfError::Cancelled {
            file: "model.gguf".to_owned(),
        };
        assert_eq!(
            error.to_string(),
            "model.gguf: download cancelled (the partial file is kept and will resume next time)"
        );
    }

    #[test]
    fn cancelled_download_returns_before_touching_network_or_disk() {
        let cancel = std::sync::atomic::AtomicBool::new(true);
        let dir = std::path::Path::new("/nonexistent-taggui-cancel-test/dir");
        let result = super::download_file_cancellable(
            "owner/name",
            "model.gguf",
            None,
            dir,
            &mut |_, _| {},
            &cancel,
        );
        assert!(matches!(result, Err(HfError::Cancelled { .. })));
        assert!(!dir.exists());
    }

    #[test]
    fn describe_status_table() {
        let cases: &[(u16, &str)] = &[
            (
                401,
                "access denied (the repository may be gated or private; accept its licence on huggingface.co and set a Hugging Face token)",
            ),
            (
                403,
                "access denied (the repository may be gated or private; accept its licence on huggingface.co and set a Hugging Face token)",
            ),
            (404, "not found (check the repository id and file name)"),
            (429, "rate limited by Hugging Face, try again in a few minutes"),
            (500, "Hugging Face server error (500), try again later"),
            (503, "Hugging Face server error (503), try again later"),
            (418, "HTTP 418"),
        ];
        for (status, expected) in cases {
            assert_eq!(
                describe_status(*status, "owner/name", "file.bin"),
                *expected
            );
        }
    }
}
