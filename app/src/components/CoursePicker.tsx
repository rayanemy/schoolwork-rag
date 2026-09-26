import type { Course } from "../api";

type Props = {
  courses: Course[];
  selected: string | null;
  onSelect: (course: string | null) => void;
};

export default function CoursePicker({ courses, selected, onSelect }: Props) {
  return (
    <nav className="courses">
      <button className={selected === null ? "active" : ""} onClick={() => onSelect(null)}>
        Tous
      </button>
      {courses.map((c) => (
        <button
          key={c.course}
          className={[selected === c.course && "active", c.exam_taken && "done"]
            .filter(Boolean)
            .join(" ")}
          title={`${c.documents} documents${c.exam_taken ? " · examen passé" : ""}`}
          onClick={() => onSelect(c.course)}
        >
          {c.course}
        </button>
      ))}
    </nav>
  );
}
