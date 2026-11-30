import { useEffect, useState } from 'react';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

const tabs = [
  { id: 'ask', label: 'Ask Reports' },
  { id: 'insights', label: 'Insights' },
  { id: 'evaluation', label: 'Evaluation' },
];

function AskReports() {
  const [question, setQuestion] = useState('');
  const [pending, setPending] = useState(false);
  const [answer, setAnswer] = useState(null);
  const [error, setError] = useState('');

  async function submitQuestion(event) {
    event.preventDefault();
    if (!question.trim()) return;
    setPending(true);
    setAnswer(null);
    setError('');
    try {
      const response = await fetch(`${API_BASE_URL}/api/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: question.trim() }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || 'Could not search the reports.');
      setAnswer(result);
    } catch (err) {
      setError(err.message || 'Could not reach the report service.');
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="content-card" aria-labelledby="ask-title">
      <div className="card-heading">
        <div>
          <p className="eyebrow">REPORT Q&amp;A</p>
          <h2 id="ask-title">Ask the annual reports</h2>
        </div>
        <span className="status-pill"><span /> Report-grounded</span>
      </div>
      <form onSubmit={submitQuestion}>
        <label className="sr-only" htmlFor="question">Your question</label>
        <textarea
          id="question"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="For example: What was TCS revenue from operations in FY 2025–26?"
          rows="3"
        />
        <div className="form-footer">
          <span>Answers include company, report, and PDF page citations.</span>
          <button className="primary-button" disabled={!question.trim() || pending}>
            {pending ? 'Searching…' : 'Ask question'} <span aria-hidden="true">↗</span>
          </button>
        </div>
      </form>
      {error && <p className="error-message" role="alert">{error}</p>}
      {answer ? (
        <div className="answer-panel" aria-live="polite">
          <p className="answer-label">ANSWER</p>
          <p className="answer-text">{answer.answer}</p>
          {answer.sources?.length > 0 && (
            <div className="answer-sources">
              <p className="answer-label">SOURCES</p>
              {answer.sources.map((source) => (
                <div className="citation" key={source.ref}>
                  <span className="citation-ref">[{source.ref}]</span>
                  <span><strong>{source.company}</strong> · {source.report_title} · PDF p. {source.pdf_page}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : !error ? (
        <div className="empty-state" aria-live="polite">
          <span className="empty-icon" aria-hidden="true">⌕</span>
          <p>Your answer will appear here with supporting report pages.</p>
        </div>
      ) : null}
    </section>
  );
}

function Insights() {
  const [query, setQuery] = useState('');
  const [data, setData] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');

  async function submitQuery(event) {
    event.preventDefault();
    if (!query.trim()) return;
    setPending(true);
    setError('');
    setData(null);
    try {
      const response = await fetch(`${API_BASE_URL}/api/insights/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: query.trim() }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || 'Could not build this insight.');
      setData(result);
    } catch (err) {
      setError(err.message || 'Could not reach the insights service.');
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="content-card" aria-labelledby="insights-title">
      <div className="card-heading">
        <div>
          <p className="eyebrow">COMPANY COMPARISON</p>
          <h2 id="insights-title">Insights dashboard</h2>
        </div>
        <span className="status-pill muted-pill">Ask for a metric</span>
      </div>
      <form onSubmit={submitQuery}>
        <label className="sr-only" htmlFor="insights-query">What would you like to compare?</label>
        <textarea
          id="insights-query"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Try: Compare employee headcount, AI investment, attrition, geographic mix, or stated risks"
          rows="2"
        />
        <div className="form-footer">
          <span>Charts: revenue, net profit, and headcount. Ask Reports handles other disclosures with citations.</span>
          <button className="primary-button" disabled={!query.trim() || pending}>
            {pending ? 'Building insight…' : 'Show insight'} <span aria-hidden="true">↗</span>
          </button>
        </div>
      </form>
      {error ? <p className="error-message" role="alert">{error}</p> : data?.message ? (
        <p className="empty-state" role="status">{data.message}</p>
      ) : data?.answer ? (
        <div className="answer-panel" aria-live="polite">
          <p className="answer-label">REPORT-GROUNDED COMPARISON</p>
          <p className="answer-text">{data.answer}</p>
          {data.sources?.length > 0 && (
            <div className="answer-sources">
              <p className="answer-label">SOURCES</p>
              {data.sources.map((source) => (
                <div className="citation" key={source.ref}>
                  <span className="citation-ref">[{source.ref}]</span>
                  <span><strong>{source.company}</strong> · {source.report_title} · PDF p. {source.pdf_page}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : data?.values?.length ? (
        <>
          <div className="chart-frame">
            <img
              src={`${API_BASE_URL}${data.chart_url}${data.chart_url.includes('?') ? '&' : '?'}v=${encodeURIComponent(query)}`}
              alt={`${data.metric} for FY ${data.fiscal_year}`}
            />
          </div>
          <div className="metric-table-wrap">
            <table className="metric-table">
              <thead><tr><th>Company</th><th>{data.metric} ({data.unit})</th><th>Source</th></tr></thead>
              <tbody>
                {data?.values?.map((item) => (
                  <tr key={item.company}>
                    <td>{item.company}</td>
                    <td>{item.value.toLocaleString('en-IN')}</td>
                    <td><span>[{item.ref}] </span><a href={item.source_url} target="_blank" rel="noreferrer">{item.report_title}, PDF p. {item.pdf_page}</a></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="source-note">{data.metric} · FY {data.fiscal_year} · {data.metric_id === 'headcount' ? 'Company-reported totals; workforce definitions may differ by report.' : 'Values transcribed from each report’s consolidated financial statements.'}</p>
        </>
      ) : <div className="empty-state"><span className="empty-icon" aria-hidden="true">⌕</span><p>Ask for a metric to generate a chart and cited comparison.</p></div>}
    </section>
  );
}

const evaluationMetrics = [
  ['context_precision', 'Context precision'],
  ['context_recall', 'Context recall'],
  ['faithfulness', 'Faithfulness'],
  ['answer_relevancy', 'Answer relevancy'],
  ['correctness', 'Correctness'],
  ['citation_accuracy', 'Citation accuracy'],
  ['refusal_accuracy', 'Refusal accuracy'],
];

function Evaluation() {
  const [overview, setOverview] = useState(null);
  const [result, setResult] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    fetch(`${API_BASE_URL}/api/evaluation/overview`)
      .then(async (response) => {
        const body = await response.json();
        if (!response.ok) throw new Error(body.detail || 'Could not load the evaluation set.');
        return body;
      })
      .then(setOverview)
      .catch((err) => setError(err.message || 'Could not load evaluation information.'));
  }, []);

  async function runEvaluation() {
    setPending(true);
    setError('');
    setResult(null);
    try {
      const response = await fetch(`${API_BASE_URL}/api/evaluation/run`, { method: 'POST' });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || 'Evaluation could not complete.');
      setResult(body);
    } catch (err) {
      setError(err.message || 'Could not reach the evaluation service.');
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="content-card" aria-labelledby="evaluation-title">
      <div className="card-heading">
        <div>
          <p className="eyebrow">RAG QUALITY CHECK</p>
          <h2 id="evaluation-title">Evaluate the report assistant</h2>
        </div>
        <span className="status-pill muted-pill">{overview ? `${overview.case_count} golden cases` : 'Loading set…'}</span>
      </div>
      <p className="intro-copy evaluation-copy">
        Run the app’s retriever and answerer against a report-based golden set. The evaluation scores evidence quality, answer quality, citations, and refusals.
      </p>
      {overview && (
        <div className="coverage-list" aria-label="Golden set coverage">
          {Object.entries(overview.categories).map(([category, count]) => (
            <span className="coverage-chip" key={category}>{category.replaceAll('_', ' ')} <strong>{count}</strong></span>
          ))}
        </div>
      )}
      <div className="evaluation-controls">
        <button className="primary-button" onClick={runEvaluation} disabled={pending || !overview}>
          {pending ? 'Evaluating…' : 'Run full evaluation'} <span aria-hidden="true">↗</span>
        </button>
        <span>Uses Groq for generated answers and LLM judging; a full run can make up to two requests per case.</span>
      </div>
      {error && <p className="error-message" role="alert">{error}</p>}
      {pending && <p className="evaluation-progress" role="status">Running every golden question through retrieval, answer generation, and scoring. This can take a few minutes.</p>}
      {result && (
        <div className="evaluation-results" aria-live="polite">
          <div className="evaluation-summary">
            <div><strong>{result.passed_cases}/{result.case_count}</strong><span>cases meet all 0.70 thresholds</span></div>
            <div><strong>{result.duration_seconds}s</strong><span>evaluation time</span></div>
          </div>
          <div className="score-grid">
            {evaluationMetrics.map(([key, label]) => (
              <div className="score-card" key={key}>
                <span>{label}</span>
                <strong>{result.scores[key] == null ? '—' : `${Math.round(result.scores[key] * 100)}%`}</strong>
              </div>
            ))}
          </div>
          <h3 className="case-list-title">Golden case results</h3>
          <div className="evaluation-case-list">
            {result.results.map((item) => (
              <details className="evaluation-case" key={item.id}>
                <summary>
                  <span className={item.diagnosis.length ? 'case-indicator failed' : 'case-indicator'}>{item.diagnosis.length ? 'Needs review' : 'Passed'}</span>
                  <span>{item.question}</span>
                </summary>
                <div className="evaluation-case-body">
                  <p><strong>Answer:</strong> {item.answer}</p>
                  <p><strong>Retrieved chunks:</strong> {item.retrieved_count} · <strong>Expected:</strong> {item.answerable ? 'answer from report' : 'refuse as not found'}</p>
                  {item.sources?.length > 0 && <p><strong>Cited:</strong> {item.sources.map((source) => `${source.company} p. ${source.pdf_page}`).join('; ')}</p>}
                  <div className="case-scores">
                    {evaluationMetrics.map(([key, label]) => item.scores[key] != null && (
                      <span key={key}>{label}: {Math.round(item.scores[key] * 100)}%</span>
                    ))}
                  </div>
                  {item.diagnosis.length > 0 && <ul className="diagnosis-list">{item.diagnosis.map((note) => <li key={note}>{note}</li>)}</ul>}
                  {item.judge_reason && <p className="judge-reason">Judge: {item.judge_reason}</p>}
                </div>
              </details>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState('ask');

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="#home" aria-label="Annual Report Insights home">
          <span className="brand-mark">AR</span>
          <span>Annual Report Insights</span>
        </a>
        <span className="topbar-note">Evidence from company annual reports</span>
      </header>
      <section className="workspace">
        <div className="intro">
          <p className="eyebrow">HCL GROUP PROJECT</p>
          <h1>Understand the reports.<br /><span>Compare with confidence.</span></h1>
          <p className="intro-copy">Explore company disclosures and trace every insight back to its source.</p>
        </div>
        <nav className="tabs" aria-label="Project sections">
          {tabs.map((tab) => (
            <button
              className={`tab${activeTab === tab.id ? ' active' : ''}`}
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              aria-current={activeTab === tab.id ? 'page' : undefined}
            >{tab.label}</button>
          ))}
        </nav>
        {activeTab === 'ask' ? <AskReports /> : activeTab === 'insights' ? <Insights /> : <Evaluation />}
        <footer className="page-footer">Built around verified sources <span>•</span> NSE-listed IT companies</footer>
      </section>
    </main>
  );
}
