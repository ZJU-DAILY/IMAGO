/** POSTs a form to a memory API, reporting the upload's progress (0–1); resolves with the API's data. */
export function upload<T>(url: string, form: FormData, onProgress: (fraction: number) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", url);
    request.upload.onprogress = (event) => { if (event.lengthComputable) onProgress(event.loaded / event.total); };
    request.upload.onload = () => onProgress(1);
    request.onload = () => {
      let result: { ok?: boolean; data?: T; error?: string } = {};
      try { result = JSON.parse(request.responseText); } catch { /* reported below */ }
      if (result.ok) resolve(result.data as T); else reject(new Error(result.error || "Import failed"));
    };
    request.onerror = () => reject(new Error("The upload was interrupted. Check the connection and retry."));
    request.send(form);
  });
}
