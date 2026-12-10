import { ShieldAlert } from "lucide-react";
import Link from "next/link";

export default function UploadRestrictedPage() {
  return (
    <div className="mx-auto max-w-2xl px-4 py-16 sm:px-6 lg:px-8">
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-blue-50 text-blue-700">
          <ShieldAlert className="h-6 w-6" />
        </div>
        <h1 className="mt-4 text-xl font-bold text-slate-900">
          Administrator Access Required
        </h1>
        <p className="mt-2 text-sm text-slate-600">
          Uploading and publishing university announcements is restricted to authorized College
          Administrators. Students can browse all published summaries and deadlines on the
          dashboard.
        </p>
        <div className="mt-6 flex flex-wrap justify-center gap-3">
          <Link
            href="/dashboard"
            className="rounded-lg bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
          >
            Go to Student Dashboard
          </Link>
          <Link
            href="/admin"
            className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100"
          >
            College Admin Panel
          </Link>
        </div>
      </div>
    </div>
  );
}
