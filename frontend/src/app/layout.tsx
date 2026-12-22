
import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Asset Health Intelligence | Industrial AI",
  description:
    "Explainable AI-powered industrial asset monitoring and predictive maintenance platform.",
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
