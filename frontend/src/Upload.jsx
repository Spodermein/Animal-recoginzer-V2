export default function Upload({ onResult, onImage }) {
  const handleUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    // show preview immediately
    onImage(URL.createObjectURL(file));

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        throw new Error("Backend error");
      }

      const data = await res.json();
      onResult(data);
    } catch (err) {
      console.error(err);
      alert("Prediction failed. Is the backend running?");
    }
  };

  return (
    <div style={{ marginBottom: "1rem" }}>
      <label style={styles.uploadBtn}>
        Upload Image
        <input
          type="file"
          accept="image/*"
          onChange={handleUpload}
          hidden
        />
      </label>
    </div>
  );
}

const styles = {
  uploadBtn: {
    display: "inline-block",
    padding: "10px 16px",
    background: "#4fd1c5",
    color: "#000",
    borderRadius: "8px",
    cursor: "pointer",
    fontWeight: "bold",
  },
};
