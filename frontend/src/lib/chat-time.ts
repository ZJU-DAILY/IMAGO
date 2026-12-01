/** The same local 24-hour HH:mm clock used by the Omni conversation. */
export function chatTime(value?: string): string {
  if (!value) return "";
  const clock = value.match(/^(\d{1,2}):(\d{2})(?::\d{2})?$/);
  if (clock) return `${clock[1].padStart(2, "0")}:${clock[2]}`;
  if (/^\d{4}-\d{2}-\d{2}$/.test(value)) return ""; // A historical date is not a recorded clock time.
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false });
}
