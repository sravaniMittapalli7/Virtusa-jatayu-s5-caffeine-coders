import { useMemo, useState } from 'react'
import './App.css'

function App() {
  const [issue, setIssue] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [query, setQuery] = useState('')

  const apiUrl = useMemo(
    () => import.meta.env.VITE_TRIAGE_API_URL || 'http://localhost:5001/triage',
    [],
  )

  const parseResponse = (payload) => {
    if (!payload) {
      return null
    }

    if (payload.triage && typeof payload.triage === 'object') {
      return payload.triage
    }

    return payload
  }

  const onSubmit = async (event) => {
    event.preventDefault()
    setLoading(true)
    setError('')
    setResult(null)
    setQuery('')

    try {
      const response = await fetch(apiUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ issue }),
      })

      if (!response.ok) {
        throw new Error(`API returned ${response.status}`)
      }

      const payload = await response.json()
      setQuery(payload.query || '')
      setResult(parseResponse(payload))
    } catch (requestError) {
      setError(`API unavailable (${requestError.message}).`)
      setResult(null)
      setQuery('')
    } finally {
      setLoading(false)
    }
  }

  const renderList = (value) => {
    if (!Array.isArray(value)) {
      return []
    }
    return value
      .map((item) => {
        if (typeof item === 'string') {
          return item
        }
        if (item && typeof item === 'object') {
          const localId = item['local-id'] || item.local_id
          if (localId) {
            return `[DocumentID=${localId}]`
          }
          return JSON.stringify(item)
        }
        return String(item)
      })
      .filter(Boolean)
  }

  const formatSplunkQuery = (value) => {
    if (!value) {
      return ''
    }

    return String(value)
      .replace(/```spl/gi, '')
      .replace(/```/g, '')
      .replace(/^(Query|Splunk Query)\s*:\s*/i, '')
      .trim()
  }

  const queries = renderList(result?.AdditionalQueries)

  return (
    <div className="page">
      <header className="header">
        <h1>Incident Triage Console</h1>
        <p>Incident analysis dashboard</p>
      </header>

      <form className="searchBar" onSubmit={onSubmit}>
        <input
          type="text"
          value={issue}
          onChange={(event) => setIssue(event.target.value)}
          placeholder="Describe the issue..."
        />
        <button type="submit" disabled={loading || !issue.trim()}>
          {loading ? 'Analyzing...' : 'Analyze'}
        </button>
      </form>

      {error && <p className="errorBanner">{error}</p>}

      {loading && (
        <section className="loaderCard" aria-live="polite">
          <div className="spinner" aria-hidden="true"></div>
          <p>Running analysis...</p>
        </section>
      )}

      {!loading && query && (
        <section className="card span2">
          <h2>Generated Splunk Query</h2>
          <code>{formatSplunkQuery(query)}</code>
        </section>
      )}

      {!loading && (
      <main className="grid">
        <section className="card span2">
          <h2>Splunk Logs Summary</h2>
          <p>{result?.SplunkLogsSummary || 'Run an analysis to view results.'}</p>
        </section>

        <section className="card">
          <h2>Root Cause</h2>
          <p>{result?.RootCause || 'Not provided'}</p>
        </section>

        <section className="card">
          <h2>Severity</h2>
          <p className="severity">{result?.Severity || 'Unknown'}</p>
        </section>

        <section className="card span2">
          <h2>Impact</h2>
          <p>{result?.Impact || 'Not provided'}</p>
        </section>

        <section className="card">
          <h2>Relevant Documents</h2>
          <ul>
            {renderList(result?.RelevantDocuments).map((item, index) => (
              <li key={`doc-${index}`}>{item}</li>
            ))}
          </ul>
        </section>

        <section className="card">
          <h2>Actionable Insights</h2>
          <ul>
            {renderList(result?.ActionableInsights).map((item, index) => (
              <li key={`insight-${index}`}>{item}</li>
            ))}
          </ul>
        </section>

        <section className="card span2">
          <h2>Fix Steps</h2>
          <ul>
            {renderList(result?.FixSteps).map((item, index) => (
              <li key={`fix-${index}`}>{item}</li>
            ))}
          </ul>
        </section>

        <section className="card span2">
          <h2>Additional Queries</h2>
          <div className="queryList">
            {queries.map((query, index) => (
              <div key={`query-${index}`} className="queryRow">
                <code>{query}</code>
                <button
                  type="button"
                  onClick={() => navigator.clipboard.writeText(query)}
                >
                  Copy
                </button>
              </div>
            ))}
            {!queries.length && <p>No queries returned yet.</p>}
          </div>
        </section>
      </main>
      )}
    </div>
  )
}

export default App
