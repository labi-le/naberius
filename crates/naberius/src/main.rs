use std::{net::SocketAddr, sync::Arc};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{
        Multipart, State,
        ws::{Message, Utf8Bytes, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Serialize;
use tokio::sync::Semaphore;
use tracing::info;

#[derive(Clone)]
struct App {
    model: Arc<gigaam::Model>,
    slots: Arc<Semaphore>,
    key: Arc<str>,
}

#[derive(Serialize)]
struct TranscriptionResponse {
    text: String,
}

#[derive(Serialize)]
struct ErrorDetail {
    message: String,
    r#type: &'static str,
}

#[derive(Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter("naberius=info")
        .try_init()
        .map_err(|error| anyhow::anyhow!("tracing init: {error}"))?;
    let model_dir = std::env::var("NABERIUS_MODEL_DIR")
        .unwrap_or_else(|_| String::from("/var/lib/naberius/onnx"));
    let bind_addr =
        std::env::var("NABERIUS_BIND_ADDR").unwrap_or_else(|_| String::from("127.0.0.1:8098"));
    let bind: SocketAddr = bind_addr.parse().context("parsing NABERIUS_BIND_ADDR")?;
    let key: Arc<str> = std::env::var("NABERIUS_API_KEY")
        .context("NABERIUS_API_KEY must be set")
        .map(String::into_boxed_str)?
        .into();
    let queue = std::env::var("NABERIUS_QUEUE").map_or(Ok(2_usize), |value| {
        value.parse().context("parsing NABERIUS_QUEUE")
    })?;
    let provider =
        std::env::var("NABERIUS_EXECUTION_PROVIDER").unwrap_or_else(|_| String::from("cpu"));
    let cpu_only = provider != "rocm";

    let config = gigaam::Config {
        model_dir: model_dir.clone().into(),
        cpu_only,
    };
    let model = Arc::new(gigaam::Model::load(&config).context("loading the gigaam model")?);
    model.warmup().context("warming up the gigaam model")?;
    let app = App {
        model,
        slots: Arc::new(Semaphore::new(queue)),
        key,
    };
    let router = Router::new()
        .route("/health", get(health))
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/v1/audio/stream", get(stream))
        .with_state(app);
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .with_context(|| format!("binding {bind}"))?;
    info!(%bind, model_dir, cpu_only, queue, "naberius listening");
    axum::serve(listener, router)
        .await
        .context("serving the HTTP API")
}

async fn health(State(app): State<App>) -> Response {
    Json(serde_json::json!({
        "status": "ok",
        "provider": app.model.provider(),
        "available_slots": app.slots.available_permits()
    }))
    .into_response()
}

async fn transcribe(
    State(app): State<App>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    if !authorized(&headers, &app.key) {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "invalid api key",
            "authentication_error",
        );
    }
    let Ok(permit) = app.slots.clone().try_acquire_owned() else {
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "inference queue is full",
            "rate_limit_error",
        );
    };
    let mut audio: Option<Vec<i16>> = None;
    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(error) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    error.to_string(),
                    "invalid_request_error",
                );
            }
        };
        if field.name() == Some("file") {
            let bytes = match field.bytes().await {
                Ok(bytes) => bytes,
                Err(error) => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        error.to_string(),
                        "invalid_request_error",
                    );
                }
            };
            match gigaam::decode_wav(&bytes) {
                Ok(pcm) => audio = Some(pcm),
                Err(error) => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        format!("decoding audio: {error:#}"),
                        "invalid_request_error",
                    );
                }
            }
        }
    }
    let Some(pcm) = audio else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "a `file` audio field is required",
            "invalid_request_error",
        );
    };
    let model = Arc::clone(&app.model);
    let transcription = match tokio::task::spawn_blocking(move || model.transcribe(&pcm)).await {
        Ok(Ok(transcription)) => transcription,
        Ok(Err(error)) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("transcription failed: {error:#}"),
                "server_error",
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("worker panicked: {error}"),
                "server_error",
            );
        }
    };
    drop(permit);
    Json(TranscriptionResponse {
        text: transcription.text,
    })
    .into_response()
}

async fn stream(State(app): State<App>, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| stream_socket(socket, app))
}

async fn stream_socket(mut socket: WebSocket, app: App) {
    let session = Arc::new(std::sync::Mutex::new(app.model.stream()));
    let Ok(permit) = app.slots.clone().try_acquire_owned() else {
        let _ = socket
            .send(Message::Text(Utf8Bytes::from(String::from(
                "{\"error\":\"inference queue is full\"}",
            ))))
            .await;
        return;
    };
    while let Some(Ok(message)) = socket.recv().await {
        match message {
            Message::Binary(bytes) => {
                let Some(pcm) = decode_pcm(&bytes) else {
                    continue;
                };
                let session = Arc::clone(&session);
                let Ok(Ok(update)) = tokio::task::spawn_blocking(move || {
                    session
                        .lock()
                        .map_err(|_| anyhow::anyhow!("the streaming session lock is poisoned"))?
                        .push(&pcm)
                })
                .await
                else {
                    break;
                };
                let payload = serde_json::json!({ "text": update.text, "delta": update.delta });
                if socket
                    .send(Message::Text(Utf8Bytes::from(payload.to_string())))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            Message::Text(text) if text.as_str() == "flush" => {
                let session = Arc::clone(&session);
                let Ok(Ok(transcription)) = tokio::task::spawn_blocking(move || {
                    session
                        .lock()
                        .map_err(|_| anyhow::anyhow!("the streaming session lock is poisoned"))?
                        .flush()
                })
                .await
                else {
                    break;
                };
                let payload = serde_json::json!({ "text": transcription.text, "final": true });
                let _ = socket
                    .send(Message::Text(Utf8Bytes::from(payload.to_string())))
                    .await;
                break;
            }
            Message::Close(_) => break,
            Message::Text(_) | Message::Ping(_) | Message::Pong(_) => {}
        }
    }
    drop(permit);
}

fn decode_pcm(bytes: &[u8]) -> Option<Vec<i16>> {
    let (pairs, tail) = bytes.as_chunks::<2>();
    if !tail.is_empty() {
        return None;
    }
    Some(pairs.iter().map(|pair| i16::from_le_bytes(*pair)).collect())
}

fn authorized(headers: &HeaderMap, key: &str) -> bool {
    let Some(value) = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let Some(token) = value.strip_prefix("Bearer ") else {
        return false;
    };
    token == key
}

fn api_error(status: StatusCode, message: impl Into<String>, kind: &'static str) -> Response {
    (
        status,
        Json(ErrorBody {
            error: ErrorDetail {
                message: message.into(),
                r#type: kind,
            },
        }),
    )
        .into_response()
}
