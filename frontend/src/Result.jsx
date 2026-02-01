export default function Result({ result }) {
  if (!result) return null;

  return (
    <div>
      <h2>Prediction</h2>
      <p>
        <strong>{result.top1.class}</strong> —{" "}
        {(result.top1.confidence * 100).toFixed(2)}%
      </p>

      <h3>Top 5</h3>
      <ul>
        {result.top5.map((r, i) => (
          <li key={i}>
            {r.class} — {(r.confidence * 100).toFixed(2)}%
          </li>
        ))}
      </ul>
    </div>
  );
}
