export function BrandMark({ size = 34 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 38 38"
      fill="none"
      aria-hidden="true"
      className="brand-mark"
    >
      <path
        d="M19 3.5 30.6 8v9.9c0 6.9-4.3 12.4-11.6 16.1C11.7 30.3 7.4 24.8 7.4 17.9V8L19 3.5Z"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <path
        d="M19 9.2 25.3 21H12.7L19 9.2Z"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinejoin="round"
      />
      <path d="M15.5 21v5.2M22.5 21v5.2M15.5 23.7h7" stroke="currentColor" strokeWidth="1.4" />
      <circle cx="19" cy="14.8" r="1.05" fill="currentColor" />
    </svg>
  );
}
