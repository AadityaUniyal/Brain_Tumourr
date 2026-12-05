import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { SliceResult } from '../components/SliceResult';
import { sliceResult } from './fixtures';

describe('SliceResult', () => {
  it('renders an accepted result as a prediction, without abstention styling', () => {
    const { container } = render(<SliceResult result={sliceResult(true)} />);
    const decision = container.querySelector('[data-decision]');
    expect(decision).toHaveAttribute('data-decision', 'accepted');
    expect(decision).toHaveClass('decision--accepted');
    expect(screen.getByRole('heading', { level: 2, name: 'Glioma' })).toBeInTheDocument();
    expect(screen.queryByText(/abstained/i)).toBeNull();
    expect(screen.getByText('in distribution')).toBeInTheDocument();
    expect(container.querySelector('.slice-result')).toHaveClass('is-accepted');
  });

  it('renders an abstained result distinctly, with reasons and no endorsed label', () => {
    const { container } = render(<SliceResult result={sliceResult(false)} />);
    const decision = container.querySelector('[data-decision]');
    expect(decision).toHaveAttribute('data-decision', 'abstained');
    expect(decision).toHaveClass('decision--abstained');
    expect(decision).not.toHaveClass('decision--accepted');
    expect(screen.getByRole('heading', { level: 2, name: 'No prediction offered' })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { level: 2, name: 'Glioma' })).toBeNull();
    expect(screen.getByText('conformal set has 2 classes')).toBeInTheDocument();
    expect(screen.getByText('out of distribution', { selector: 'li' })).toBeInTheDocument();
    expect(screen.getByText(/not endorsed/i)).toBeInTheDocument();
    expect(container.querySelector('.slice-result')).toHaveClass('is-abstained');
  });

  it('shows the model id, conformal set and RANO measurement', () => {
    render(<SliceResult result={sliceResult(true)} />);
    expect(screen.getByText('neurovision-dualhead-v2')).toBeInTheDocument();
    expect(screen.getByText(/\{ Glioma \}/)).toBeInTheDocument();
    expect(screen.getByText('15.8 × 13.0 mm')).toBeInTheDocument();
  });
});
