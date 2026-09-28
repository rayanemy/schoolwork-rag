import { type Answer, fileName } from "../api";

type Props = { answer: Answer; selected: number; onSelect: (number: number) => void };

export default function SourceList({ answer, selected, onSelect }: Props) {
  return (
    <ol className="sources">
      {answer.sources.map((hit, i) => {
        const number = i + 1;
        const cited = answer.cited.includes(number);
        return (
          <li
            key={`${hit.document}-${hit.page}-${i}`}
            className={[number === selected && "active", !cited && "uncited"]
              .filter(Boolean)
              .join(" ")}
            onClick={() => onSelect(number)}
          >
            <span className="number">{number}</span>
            <span className="name">
              {fileName(hit.document)}
              {hit.page && <span className="page"> p.{hit.page}</span>}
            </span>
            <span className="tags">
              <span className="tag">{hit.course}</span>
              <span className="tag">{hit.type}</span>
            </span>
          </li>
        );
      })}
    </ol>
  );
}
