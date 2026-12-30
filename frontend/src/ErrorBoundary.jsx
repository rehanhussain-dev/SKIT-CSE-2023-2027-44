import { Component } from 'react';

// Catches a crash inside its children and shows a short message instead.
// The rest of the page keeps working.
class ErrorBoundary extends Component {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error) {
    console.error('A part of the page failed:', error);
  }

  render() {
    if (this.state.failed) {
      return (
        <div className="state-box" role="alert">
          <p>{this.props.message}</p>
        </div>
      );
    }
    return this.props.children;
  }
}

export default ErrorBoundary;