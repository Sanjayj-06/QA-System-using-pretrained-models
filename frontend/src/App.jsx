import { useEffect, useMemo, useState } from "react";

const defaultQuery = "What is the minimum attendance required for exams?";

function App() {
  const [question, setQuestion] = useState(defaultQuery);
  const [topK, setTopK] = useState(8);
  const [demos, setDemos] = useState([]);
  const [selectedDemo, setSelectedDemo] = useState("");
  const [context, setContext] = useState("");
  const [customContext, setCustomContext] = useState("");
  const [showFullContext, setShowFullContext] = useState(true);
  const [useCustomCorpus, setUseCustomCorpus] = useState(false);
  const [loading, setLoading] = useState(false);
  const [applyingCorpus, setApplyingCorpus] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    const boot = async () => {
      try {
        const [qResp, cResp] = await Promise.all([
          fetch("/api/demo-queries"),
          fetch("/api/context"),
        ]);

        const qData = await qResp.json();
        const cData = await cResp.json();

        setDemos(qData.queries || []);
        setContext(cData.context || "");
        setCustomContext(cData.context || "");
      } catch {
        setError("Could not connect to backend API. Start FastAPI server first.");
      }
    };

    boot();
  }, []);

  const handleDemoChange = (value) => {
    setSelectedDemo(value);
    if (value) {
      setQuestion(value);
    }
  };

  const handleQuestionChange = (value) => {
    setQuestion(value);
    if (selectedDemo && value !== selectedDemo) {
      setSelectedDemo("");
    }
  };

  const runPipeline = async () => {
    if (!question.trim()) {
      setError("Please enter a valid question.");
      return;
    }

    setError("");
    setLoading(true);

    try {
      const resp = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question.trim(), top_k: topK }),
      });

      if (!resp.ok) {
        const payload = await resp.json();
        throw new Error(payload.detail || "Failed to process question.");
      }

      const payload = await resp.json();
      setResult(payload);
    } catch (err) {
      setError(err.message || "Unexpected error during QA run.");
    } finally {
      setLoading(false);
    }
  };

  const applyCorpus = async () => {
    if (!customContext.trim() || customContext.trim().length < 20) {
      setError("Custom corpus should be at least 20 characters.");
      return;
    }

    setApplyingCorpus(true);
    setError("");

    try {
      const resp = await fetch("/api/context", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ corpus: customContext }),
      });

      if (!resp.ok) {
        throw new Error("Failed to apply corpus.");
      }

      setContext(customContext);
    } catch {
      setError("Could not apply custom corpus.");
    } finally {
      setApplyingCorpus(false);
    }
  };

  const snippet = useMemo(() => {
    if (!result || !context) return "";
    const radius = 120;
    const left = Math.max(result.start - radius, 0);
    const right = Math.min(result.end + radius, context.length);
    return `${context.slice(left, result.start)}<mark>${context.slice(
      result.start,
      result.end
    )}</mark>${context.slice(result.end, right)}`;
  }, [result, context]);

  return (
    <div className="page">
      <header className="hero glass in-a">
        <p className="eyebrow">Pretrained QA + BERT Span Heads</p>
        <h1>Campus QA Studio</h1>
        <p className="sub">
          See how a question moves through tokenization, start/end probability prediction,
          and final span extraction.
        </p>
      </header>

      <section className="layout">
        <aside className="panel glass in-b">
          <h2>Customize</h2>

          <label>
            Default demo question
            <select
              value={selectedDemo}
              onChange={(e) => handleDemoChange(e.target.value)}
            >
              <option value="">Select a default question</option>
              {demos.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </label>

          <label>
            Or type your own question
            <input
              type="text"
              value={question}
              onChange={(e) => handleQuestionChange(e.target.value)}
              placeholder="Type your question here"
            />
          </label>

          <label>
            Top token candidates: <strong>{topK}</strong>
            <input
              type="range"
              min="3"
              max="12"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
            />
          </label>

          <label className="checkbox">
            <input
              type="checkbox"
              checked={showFullContext}
              onChange={(e) => setShowFullContext(e.target.checked)}
            />
            Show full highlighted context
          </label>

          <label className="checkbox">
            <input
              type="checkbox"
              checked={useCustomCorpus}
              onChange={(e) => setUseCustomCorpus(e.target.checked)}
            />
            Use custom corpus
          </label>

          {useCustomCorpus && (
            <>
              <label>
                Corpus text
                <textarea
                  value={customContext}
                  onChange={(e) => setCustomContext(e.target.value)}
                  rows={12}
                />
              </label>
              <button className="btn alt" onClick={applyCorpus} disabled={applyingCorpus}>
                {applyingCorpus ? "Applying..." : "Apply Corpus"}
              </button>
            </>
          )}
        </aside>

        <main className="content">
          <section className="glass card in-c">
            <h2>Input</h2>
            <div className="flow">
              <div>
                <span>1</span>
                <p>Question + Context</p>
              </div>
              <div>
                <span>2</span>
                <p>Tokenizer</p>
              </div>
              <div>
                <span>3</span>
                <p>Start/End Heads</p>
              </div>
              <div>
                <span>4</span>
                <p>Answer Span</p>
              </div>
            </div>

            <label>
              Ask a question (editable)
              <input
                type="text"
                value={question}
                onChange={(e) => handleQuestionChange(e.target.value)}
                placeholder="What is the minimum attendance required for exams?"
              />
            </label>

            <button className="btn" onClick={runPipeline} disabled={loading}>
              {loading ? "Running QA..." : "Run QA Pipeline"}
            </button>

            {error && <p className="error">{error}</p>}
          </section>

          {result && (
            <section className="glass card in-d">
              <h2>Output</h2>
              <div className="answer">{result.answer}</div>

              <div className="metrics">
                <article>
                  <p>Confidence</p>
                  <strong>{Number(result.score).toFixed(4)}</strong>
                </article>
                <article>
                  <p>Start</p>
                  <strong>{result.start}</strong>
                </article>
                <article>
                  <p>End</p>
                  <strong>{result.end}</strong>
                </article>
                <article>
                  <p>Input Tokens</p>
                  <strong>{result.input_token_count}</strong>
                </article>
              </div>

              <div className="tables">
                <div>
                  <h3>Top Start Tokens</h3>
                  <table>
                    <thead>
                      <tr>
                        <th>Token</th>
                        <th>Prob</th>
                        <th>Range</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.top_start_tokens.map((t, idx) => (
                        <tr key={`s-${idx}`}>
                          <td>{t.token}</td>
                          <td>{Number(t.probability).toFixed(5)}</td>
                          <td>{`${t.char_start}-${t.char_end}`}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div>
                  <h3>Top End Tokens</h3>
                  <table>
                    <thead>
                      <tr>
                        <th>Token</th>
                        <th>Prob</th>
                        <th>Range</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.top_end_tokens.map((t, idx) => (
                        <tr key={`e-${idx}`}>
                          <td>{t.token}</td>
                          <td>{Number(t.probability).toFixed(5)}</td>
                          <td>{`${t.char_start}-${t.char_end}`}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <h3>Highlighted Context</h3>
              <div
                className="context"
                dangerouslySetInnerHTML={{
                  __html: showFullContext ? result.highlighted_context : snippet,
                }}
              />

              <ol className="notes">
                <li>The question and corpus are fed as one encoded transformer input.</li>
                <li>Self-attention builds context-aware token embeddings.</li>
                <li>Two QA heads score each token as start and end.</li>
                <li>The best span is decoded as extractive answer output.</li>
              </ol>
            </section>
          )}
        </main>
      </section>
    </div>
  );
}

export default App;
