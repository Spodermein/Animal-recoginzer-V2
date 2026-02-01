import { useState } from "react";
import Upload from "./Upload";
import Result from "./Result";

function App() {
  const [result, setResult] = useState(null);
  const [image, setImage] = useState(null);

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        <h1 style={styles.title}>🐾 Animal Classifier</h1>
        <p style={styles.subtitle}>
          Upload an image and the AI will guess the animal
        </p>

        <Upload
          onResult={setResult}
          onImage={setImage}
        />

        {image && (
          <img
            src={image}
            alt="preview"
            style={styles.preview}
          />
        )}

        <Result result={result} />
      </div>
    </div>
  );
}

const styles = {
  page: {
    minHeight: "100vh",
    display: "flex",
    justifyContent: "center",
    alignItems: "center",
  },
  card: {
    background: "#111",
    borderRadius: "16px",
    padding: "2rem",
    width: "360px",
    boxShadow: "0 20px 40px rgba(0,0,0,0.4)",
    textAlign: "center",
  },
  title: {
    marginBottom: "0.5rem",
  },
  subtitle: {
    fontSize: "0.9rem",
    opacity: 0.7,
    marginBottom: "1.5rem",
  },
  preview: {
    width: "100%",
    borderRadius: "12px",
    marginTop: "1rem",
    marginBottom: "1rem",
  },
};

export default App;
