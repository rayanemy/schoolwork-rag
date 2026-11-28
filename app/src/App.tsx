import { useEffect, useState } from "react";

import {
  type Answer,
  type Course,
  type PageHit,
  type RadarPage,
  askStream,
  listCourses,
} from "./api";
import AnswerCard from "./components/AnswerCard";
import CoursePicker from "./components/CoursePicker";
import PageViewer from "./components/PageViewer";
import Radar from "./components/Radar";
import SourceList from "./components/SourceList";

export default function App() {
  const [courses, setCourses] = useState<Course[]>([]);
  const [course, setCourse] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  // while the model writes: the pages it was given and the text so far
  const [sources, setSources] = useState<PageHit[]>([]);
  const [draft, setDraft] = useState("");
  const [selected, setSelected] = useState(1);
  const [opened, setOpened] = useState<RadarPage | null>(null);
  const [loading, setLoading] = useState(false);
  const [reasoning, setReasoning] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    listCourses().then(setCourses, (e: Error) => setError(e.message));
  }, []);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!question.trim() || loading) return;
    setLoading(true);
    setError("");
    setAnswer(null);
    setOpened(null);
    setSources([]);
    setDraft("");
    try {
      await askStream(question.trim(), course, reasoning, {
        onSources: (found) => {
          setSources(found);
          setSelected(1);
        },
        onToken: (text) => setDraft((previous) => previous + text),
        onDone: (result) => {
          setAnswer(result);
          setSelected(result.cited[0] ?? 1);
        },
      });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  const source = (answer?.sources ?? sources)[selected - 1];

  return (
    <div className="layout">
      <header>
        <h1>Schoolwork</h1>
        <CoursePicker
          courses={courses}
          selected={course}
          onSelect={(picked) => {
            setCourse(picked);
            setAnswer(null);
            setOpened(null);
          }}
        />
      </header>

      <main>
        <section className="conversation">
          <form onSubmit={submit} className="ask">
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) submit(e);
              }}
              placeholder={
                course ? `Une question sur ${course} ?` : "Une question sur tes cours ?"
              }
              rows={3}
            />
            <div className="ask-actions">
              <label title="Plus lent : pour les questions d'examen avec un calcul ou plusieurs étapes">
                <input
                  type="checkbox"
                  checked={reasoning}
                  onChange={(e) => setReasoning(e.target.checked)}
                />
                Raisonner d'abord
              </label>
              <button disabled={loading || !question.trim()}>
                {loading ? "Recherche…" : "Demander"}
              </button>
            </div>
          </form>
          {error && <p className="error">{error}</p>}
          {answer && <AnswerCard answer={answer} selected={selected} onCite={setSelected} />}
          {!answer && loading && (
            <Draft text={draft} found={sources.length} reasoning={reasoning} />
          )}
          {answer && !answer.declined && (
            <SourceList answer={answer} selected={selected} onSelect={setSelected} />
          )}
          {!answer && !loading && course && <Radar course={course} onOpen={setOpened} />}
        </section>

        <aside className="viewer">
          {opened ? (
            <PageViewer hit={opened} />
          ) : source ? (
            <PageViewer hit={source} number={selected} />
          ) : (
            <Placeholder />
          )}
        </aside>
      </main>
    </div>
  );
}

function Placeholder() {
  return (
    <div className="placeholder">
      <p>Les pages citées s'affichent ici.</p>
      <p className="hint">Tout reste sur ton ordinateur : cours, questions et réponses.</p>
    </div>
  );
}

function Draft({ text, found, reasoning }: { text: string; found: number; reasoning: boolean }) {
  const step = reasoning ? "réflexion" : "rédaction";
  return (
    <article className="answer writing">
      <p>{text || (found ? `${found} pages trouvées, ${step}…` : "Recherche dans tes cours…")}</p>
    </article>
  );
}
