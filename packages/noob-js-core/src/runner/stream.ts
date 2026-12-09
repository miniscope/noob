export type Unsubscribe = () => void;

export class Stream<T> {
  #subscribers = new Set<(value: T) => void>();

  push(value: T): void {
    this.#subscribers.forEach((cb) => cb(value));
  }

  subscribe(cb: (value: T) => void): Unsubscribe {
    this.#subscribers.add(cb);
    return () => this.#subscribers.delete(cb);
  }

  close(): void {
    this.#subscribers.clear();
  }
}
