import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Reliability-Oriented RAG Workbench | Evidence Sufficiency Modeling",
  description:
    "Academic research interface for Hybrid Retrieval, 5-Signal Evidence Evaluation, Evidence Sufficiency Modeling, Adaptive Decisioning, and Claim-Level Verification.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
