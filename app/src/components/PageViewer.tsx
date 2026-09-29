import { fileName, pageImageUrl } from "../api";

type Props = { hit: { document: string; page: number | null; text?: string }; number?: number };

export default function PageViewer({ hit, number }: Props) {
  const isPdf = hit.document.toLowerCase().endsWith(".pdf") && hit.page !== null;
  return (
    <figure className="page">
      <figcaption>
        {number !== undefined && <span className="number">{number}</span>}
        {hit.document.split("/").slice(0, -1).join(" / ")} / <b>{fileName(hit.document)}</b>
        {hit.page && ` · page ${hit.page}`}
      </figcaption>
      {isPdf ? (
        <img key={pageImageUrl(hit)} src={pageImageUrl(hit)} alt={`page ${hit.page}`} />
      ) : (
        <pre>{hit.text}</pre>
      )}
    </figure>
  );
}
