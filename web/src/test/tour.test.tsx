import { fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ProductTour } from '../components/ProductTour';
import { TOUR } from '../lib/tourChapters';

const renderTour = () =>
  render(
    <MemoryRouter>
      <ProductTour />
    </MemoryRouter>,
  );

afterEach(() => vi.restoreAllMocks());

describe('walkthrough video', () => {
  it('the transcript lists every caption in order, with its start time', () => {
    renderTour();
    const items = within(screen.getByRole('list', { name: 'Transcript' })).getAllByRole('listitem');
    expect(items).toHaveLength(TOUR.chapters.length);
    expect(TOUR.chapters.length).toBeGreaterThanOrEqual(6);
    TOUR.chapters.forEach((c, i) => {
      expect(items[i]).toHaveTextContent(c.kicker);
      expect(items[i]).toHaveTextContent(c.text);
    });
    expect(items[0]).toHaveTextContent('0:00');
    const times = TOUR.chapters.map((c) => c.t);
    expect([...times].sort((a, b) => a - b)).toEqual(times);
    expect(times[times.length - 1]).toBeLessThan(TOUR.duration);
  });

  it('loads nothing but the poster until play, and a chapter seeks the video', () => {
    vi.spyOn(HTMLMediaElement.prototype, 'canPlayType').mockReturnValue('probably');
    const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
    const { container } = renderTour();
    const video = container.querySelector('video')!;
    expect(video).toHaveAttribute('preload', 'none');
    expect(video).toHaveAttribute('src', TOUR.src);
    expect(video).toHaveAttribute('poster', TOUR.poster);
    expect(video).toHaveAttribute('controls');

    const c = TOUR.chapters[3];
    const button = screen.getByRole('button', { name: new RegExp(c.kicker) });
    fireEvent.click(button);
    expect(video.currentTime).toBeCloseTo(c.t, 1);
    expect(play).toHaveBeenCalled();
    expect(button).toHaveAttribute('aria-current', 'step');
  });

  it('a browser that cannot play VP9 WebM gets the poster, the transcript and a way to try it', () => {
    vi.spyOn(HTMLMediaElement.prototype, 'canPlayType').mockReturnValue('');
    const { container } = renderTour();
    expect(container.querySelector('video')).toBeNull();
    expect(screen.getByRole('img', { name: /walkthrough/i })).toHaveAttribute('src', TOUR.poster);
    expect(screen.getByText(/cannot play the video/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'try it yourself' })).toHaveAttribute('href', '/slice');
    expect(screen.queryByRole('button')).toBeNull();
  });
});
