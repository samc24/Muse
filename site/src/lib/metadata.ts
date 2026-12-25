import type { Metadata } from "next";

export const SITE_URL = "https://sameerc.com";
export const SITE_NAME = "Sameer Chaturvedi";

type PageMeta = {
  title: string;
  description: string;
  path: string;
  /** Link-preview overrides. Default to the page title and description. */
  shareTitle?: string;
  shareDescription?: string;
};

/**
 * Metadata for every page below the home page. Next replaces the layout's
 * openGraph and twitter objects instead of merging them, and drops the
 * file-based images with them, so each page has to state the full set.
 */
export function pageMetadata({
  title,
  description,
  path,
  shareTitle = `${title} -- ${SITE_NAME}`,
  shareDescription = description,
}: PageMeta): Metadata {
  const image = { width: 1200, height: 630, type: "image/png" };
  return {
    title,
    description,
    openGraph: {
      type: "website",
      url: path,
      siteName: SITE_NAME,
      title: shareTitle,
      description: shareDescription,
      images: [{ url: "/opengraph-image.png", ...image }],
    },
    twitter: {
      card: "summary_large_image",
      title: shareTitle,
      description: shareDescription,
      images: [{ url: "/twitter-image.png", ...image }],
    },
  };
}
