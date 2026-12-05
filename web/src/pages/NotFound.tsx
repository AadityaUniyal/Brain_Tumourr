import { Link } from 'react-router';
import { useTitle } from '../lib/useTitle';

export default function NotFound() {
  useTitle('Not found');
  return (
    <div className="page">
      <h1>Page not found</h1>
      <p>
        <Link to="/">Go to the home page</Link>
      </p>
    </div>
  );
}
