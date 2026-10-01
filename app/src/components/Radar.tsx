import { useEffect, useState } from "react";

import { type RadarPage, fileName, radar } from "../api";

type Props = { course: string; onOpen: (page: RadarPage) => void };

export default function Radar({ course, onOpen }: Props) {
  const [pages, setPages] = useState<RadarPage[] | null>(null);

  useEffect(() => {
    setPages(null);
    radar(course).then(setPages, () => setPages([]));
  }, [course]);

  if (pages === null) return <p className="hint">Analyse des annales…</p>;
  if (pages.length === 0) return <p className="hint">Pas d'annales pour ce cours.</p>;
  return (
    <section className="radar">
      <h2>À réviser en priorité</h2>
      <p className="hint">
        Les pages du cours dont les annales se rapprochent le plus, par nombre de pages d'examen.
      </p>
      <ol className="sources">
        {pages.map((page) => (
          <li key={`${page.document}-${page.page}`} onClick={() => onOpen(page)}>
            <span className="number">{page.exam_pages}</span>
            <span className="name">
              {fileName(page.document)}
              {page.page && <span className="page"> p.{page.page}</span>}
            </span>
            <span className="tags">
              <span className="tag">{page.type}</span>
              <span className="tag" title={page.exams.map(fileName).join("\n")}>
                {page.exams.length} annale(s)
              </span>
            </span>
          </li>
        ))}
      </ol>
    </section>
  );
}
