export type Course = { course: string; documents: number; exam_taken: boolean };

export type PageHit = {
  document: string;
  page: number | null;
  course: string;
  type: string;
  text: string;
  score: number;
};

export type RadarPage = {
  document: string;
  page: number | null;
  type: string;
  exam_pages: number;
  exams: string[];
};

export type Answer = {
  answer: string;
  declined: boolean;
  sources: PageHit[];
  cited: number[];
  timings: Record<string, number>;
  elapsed_ms: number;
};

async function call<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export const listCourses = () => call<Course[]>("/courses");

export const radar = (course: string) =>
  call<RadarPage[]>(`/courses/${encodeURIComponent(course)}/radar`);

export type StreamHandlers = {
  onSources: (sources: PageHit[]) => void;
  onToken: (text: string) => void;
  onDone: (answer: Answer) => void;
};

// reads the server-sent events of /ask/stream: sources, then tokens, then the checked answer
export async function askStream(
  question: string,
  course: string | null,
  reasoning: boolean,
  handlers: StreamHandlers,
): Promise<void> {
  const response = await fetch("/api/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, course, reasoning }),
  });
  if (!response.ok || !response.body) {
    const { detail } = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(detail);
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      const kind = block.match(/^event: (.*)$/m)?.[1];
      const data = JSON.parse(block.match(/^data: (.*)$/m)?.[1] ?? "null");
      if (kind === "sources") handlers.onSources(data);
      else if (kind === "token") handlers.onToken(data);
      else if (kind === "done") handlers.onDone(data);
      else if (kind === "error") throw new Error(data);
    }
  }
}

export const pageImageUrl = (hit: { document: string; page: number | null }, width = 900) =>
  `/api/pages/image?doc=${encodeURIComponent(hit.document)}&page=${hit.page}&width=${width}`;

export const fileName = (document: string) => document.split("/").pop() ?? document;
