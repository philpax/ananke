//! Interactive service-name picker used when `anankectl chat` is invoked
//! without an explicit model.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::{collections::HashSet, io};

use ananke_api::{
    openai::ModelsResponse,
    services::list::{ServiceSummary, ServicesResponse},
    shared::{DisableReason, ServiceStateKind},
};
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Frame,
    layout::{Constraint, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
};

use crate::{
    client::{ApiClient, ApiClientError},
    output::{StateTone, state_label, state_rank, state_tone},
};

/// Fetch services, keep those that chat can reach, and let the user pick
/// one interactively. Returns `Ok(Some(name))` on confirm, `Ok(None)`
/// on user-cancel (Esc/Ctrl+C), and short-circuits when there's nothing
/// meaningful to pick:
///   - no OpenAI-accessible services → usage error,
///   - exactly one OpenAI-accessible service → returns it without showing the UI.
///
/// `/v1/models` is the canonical "what can chat actually accept" list for
/// listed services: the daemon filters it to services whose template speaks
/// OpenAI and are currently enabled (`Idle` / `Starting` / `Running`).
/// `/api/services` supplies the unlisted ones, which this operator tool still
/// offers, and the running/idle state per row.
pub async fn pick_service(client: &ApiClient) -> Result<Option<String>, ApiClientError> {
    let resp: ServicesResponse = client.get_json("/api/services").await?;
    let openai_url = openai_url_from(&client.endpoint, resp.openai_api_port)?;
    let openai_models = fetch_openai_models(&openai_url).await?;

    let mut candidates: Vec<ServiceSummary> = resp
        .services
        .into_iter()
        .filter(|s| openai_models.contains(&s.name) || is_available_unlisted(s))
        .collect();

    // Hot models first — running, then idle, then everything else.
    // Within a tier, sort by name so the order is stable across calls.
    candidates.sort_by(|a, b| {
        state_rank(a.state)
            .cmp(&state_rank(b.state))
            .then_with(|| a.name.cmp(&b.name))
    });

    if candidates.is_empty() {
        return Err(ApiClientError::Usage(
            "no OpenAI-accessible services available — enable one whose template speaks OpenAI"
                .into(),
        ));
    }
    if candidates.len() == 1 {
        // Invariant: the length check above guarantees one candidate remains.
        let Some(candidate) = candidates.into_iter().next() else {
            unreachable!("candidates.len() == 1 implies a first element");
        };
        return Ok(Some(candidate.name));
    }

    tokio::task::spawn_blocking(move || run_picker(candidates))
        .await
        .map_err(|e| ApiClientError::Usage(format!("picker panicked: {e}")))?
}

/// Whether `service` is missing from `/v1/models` only because its config says
/// `listed = false`. Applies the daemon's other conditions for a listing.
fn is_available_unlisted(service: &ServiceSummary) -> bool {
    !service.listed
        && service.openai_compat
        && matches!(
            service.state,
            ServiceStateKind::Idle | ServiceStateKind::Starting | ServiceStateKind::Running
        )
}

/// Derive the OpenAI-compatible base URL from the management endpoint
/// by swapping the port. Mirrors the daemon's listener split.
fn openai_url_from(mgmt: &reqwest::Url, port: u16) -> Result<reqwest::Url, ApiClientError> {
    let mut openai = mgmt.clone();
    openai
        .set_port(Some(port))
        .map_err(|_| ApiClientError::Usage("management endpoint can't carry a port".into()))?;
    Ok(openai)
}

/// Fetch the set of model IDs the daemon offers for
/// `/v1/chat/completions`. Errors out if the OpenAI API is unreachable —
/// no chat will work in that state anyway, so a clear failure beats a
/// picker silently dropping every entry.
async fn fetch_openai_models(base: &reqwest::Url) -> Result<HashSet<String>, ApiClientError> {
    let url = base
        .join("v1/models")
        .map_err(|e| ApiClientError::Usage(format!("invalid openai path: {e}")))?;
    let resp = reqwest::Client::new()
        .get(url)
        .send()
        .await
        .map_err(ApiClientError::Connect)?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(ApiClientError::Http { status, body });
    }
    let payload: ModelsResponse = resp
        .json()
        .await
        .map_err(|e| ApiClientError::Parse(format!("parse /v1/models: {e}")))?;
    Ok(payload.data.into_iter().map(|m| m.id).collect())
}

fn run_picker(services: Vec<ServiceSummary>) -> Result<Option<String>, ApiClientError> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    if let Err(e) = execute!(stdout, EnterAlternateScreen) {
        let _ = disable_raw_mode();
        return Err(e.into());
    }

    let backend = ratatui::backend::CrosstermBackend::new(io::stdout());
    let mut terminal = ratatui::Terminal::new(backend)?;

    let result = picker_loop(&mut terminal, &services);

    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = disable_raw_mode();
    let _ = terminal.show_cursor();
    result
}

fn picker_loop(
    terminal: &mut ratatui::Terminal<ratatui::backend::CrosstermBackend<io::Stdout>>,
    services: &[ServiceSummary],
) -> Result<Option<String>, ApiClientError> {
    let mut selected = 0usize;
    loop {
        terminal.draw(|f| render(f, services, selected))?;
        let Event::Key(key) = event::read()? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => return Ok(None),
            KeyCode::Char('c') if ctrl => return Ok(None),
            KeyCode::Char('q') => return Ok(None),
            KeyCode::Up | KeyCode::Char('k') => {
                selected = selected.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') if selected + 1 < services.len() => {
                selected += 1;
            }
            KeyCode::Home | KeyCode::Char('g') => {
                selected = 0;
            }
            KeyCode::End | KeyCode::Char('G') => {
                selected = services.len().saturating_sub(1);
            }
            KeyCode::Enter => {
                return Ok(Some(services[selected].name.clone()));
            }
            _ => {}
        }
    }
}

fn render(f: &mut Frame, services: &[ServiceSummary], selected: usize) {
    let area = f.area();
    let chunks = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(1),
    ])
    .split(area);

    let header = Line::from(vec![
        Span::styled(
            "Select a model",
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" ({} available)", services.len()),
            Style::default().fg(Color::DarkGray),
        ),
    ]);
    f.render_widget(Paragraph::new(header), chunks[0]);

    render_list(f, chunks[1], services, selected);

    let hint = Line::from(vec![
        Span::styled("↑/↓", Style::default().fg(Color::White)),
        Span::raw(" select · "),
        Span::styled("Enter", Style::default().fg(Color::White)),
        Span::raw(" confirm · "),
        Span::styled("Esc", Style::default().fg(Color::White)),
        Span::raw(" cancel"),
    ])
    .style(Style::default().fg(Color::DarkGray));
    f.render_widget(Paragraph::new(hint), chunks[2]);
}

fn render_list(f: &mut Frame, area: Rect, services: &[ServiceSummary], selected: usize) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::DarkGray));
    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.height == 0 {
        return;
    }

    // Pin the selection in view by sliding the visible window when needed.
    let height = inner.height as usize;
    let window_top = if selected >= height {
        selected - height + 1
    } else {
        0
    };
    let visible = services.iter().enumerate().skip(window_top).take(height);

    for (row, (i, svc)) in visible.enumerate() {
        let y = inner.y + row as u16;
        let rect = Rect {
            x: inner.x,
            y,
            width: inner.width,
            height: 1,
        };
        let is_selected = i == selected;
        let prefix = if is_selected { "▶ " } else { "  " };
        let row_style = if is_selected {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        let state_color = state_color(svc.state, svc.disabled_reason);
        let unlisted = if svc.listed { "" } else { " (unlisted)" };
        let line = Line::from(vec![
            Span::styled(prefix, row_style),
            Span::styled(
                format!("{:<10}", state_label(svc.state, svc.disabled_reason)),
                Style::default().fg(state_color),
            ),
            Span::raw(" "),
            Span::styled(
                format!("{:<11}", svc.lifecycle),
                Style::default().fg(Color::DarkGray),
            ),
            Span::styled(svc.name.clone(), row_style),
            Span::styled(unlisted, Style::default().fg(Color::DarkGray)),
        ]);
        f.render_widget(Paragraph::new(line).style(row_style), rect);
    }
}

fn state_color(state: ServiceStateKind, reason: Option<DisableReason>) -> Color {
    match state_tone(state, reason) {
        StateTone::Hot => Color::Green,
        StateTone::Warm => Color::Yellow,
        StateTone::Quiet => Color::DarkGray,
        StateTone::Fault => Color::Red,
        StateTone::Plain => Color::White,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn service(openai_compat: bool, listed: bool, state: ServiceStateKind) -> ServiceSummary {
        serde_json::from_value(json!({
            "name": "demo",
            "openai_compat": openai_compat,
            "listed": listed,
            "state": state,
            "lifecycle": "on_demand",
            "priority": 50,
            "port": 8000,
        }))
        .unwrap()
    }

    #[test]
    fn unlisted_services_follow_the_listing_rules_otherwise() {
        for state in [
            ServiceStateKind::Idle,
            ServiceStateKind::Starting,
            ServiceStateKind::Running,
        ] {
            assert!(is_available_unlisted(&service(true, false, state)));
            assert!(!is_available_unlisted(&service(false, false, state)));
            assert!(!is_available_unlisted(&service(true, true, state)));
        }
        for state in [ServiceStateKind::Disabled, ServiceStateKind::Failed] {
            assert!(!is_available_unlisted(&service(true, false, state)));
        }
    }
}
