import type { Answer } from "../api";

type Props = { answer: Answer; selected: number; onCite: (number: number) => void };

// splits "text [1] more [2]" into text runs and citation numbers
function withCitations(text: string): (string | number)[] {
  return text.split(/\[(\d+)\]/).map((part, i) => (i % 2 ? Number(part) : part));
}

export default function AnswerCard({ answer, selected, onCite }: Props) {
  const seconds = (answer.elapsed_ms / 1000).toFixed(1);
  return (
    <article className={answer.declined ? "answer declined" : "answer"}>
      <p>
        {withCitations(answer.answer).map((part, i) =>
          typeof part === "number" ? (
            <button
              key={i}
              className={part === selected ? "cite active" : "cite"}
              onClick={() => onCite(part)}
            >
              {part}
            </button>
          ) : (
            part
          ),
        )}
      </p>
      <footer>
        {answer.declined
          ? `Aucune page de tes cours ne répond à cette question · ${seconds} s`
          : `${answer.cited.length} page(s) citée(s) · ${seconds} s`}
      </footer>
    </article>
  );
}
